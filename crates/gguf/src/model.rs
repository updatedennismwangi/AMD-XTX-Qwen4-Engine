//! A model made of GGUF shards.

use super::*;

/// A model made of one or more GGUF shards (`*-0000N-of-0000M.gguf`).
pub struct Model {
    pub files: Vec<GgufFile>,
    index: BTreeMap<String, usize>,
    tensors: Vec<TensorInfo>,
}

/// Paths of all shards, given the path of any shard. Non-split files return themselves.
pub fn shard_paths(path: &Path) -> Vec<PathBuf> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    // pattern: <prefix>-NNNNN-of-MMMMM.gguf
    if let Some(stem) = name.strip_suffix(".gguf")
        && stem.len() > 15
        && stem.is_char_boundary(stem.len() - 15)
        && let (prefix, tail) = stem.split_at(stem.len() - 15)
        && tail.is_ascii()
        && tail.as_bytes()[0] == b'-'
        && &tail[6..10] == "-of-"
        && tail[1..6].bytes().all(|c| c.is_ascii_digit())
        && let Ok(m) = tail[10..].parse::<usize>()
    {
        let dir = path.parent().unwrap_or(Path::new("."));
        return (1..=m)
            .map(|i| dir.join(format!("{prefix}-{i:05}-of-{m:05}.gguf")))
            .collect();
    }
    vec![path.to_path_buf()]
}

impl Model {
    /// Open a model from any of its shard paths.
    pub fn open(path: impl AsRef<Path>) -> Result<Model> {
        let paths = shard_paths(path.as_ref());
        let files = paths
            .iter()
            .enumerate()
            .map(|(i, p)| GgufFile::open(p, i))
            .collect::<Result<Vec<_>>>()?;
        if files.len() > 1 {
            let count = files[0].kv.get("split.count").and_then(Value::as_u64);
            if count != Some(files.len() as u64) {
                return bad(format!(
                    "split.count {count:?} but {} shards found",
                    files.len()
                ));
            }
            for (i, f) in files.iter().enumerate() {
                if f.kv.get("split.no").and_then(Value::as_u64) != Some(i as u64) {
                    return bad(format!("{}: split.no is not {i}", f.path.display()));
                }
            }
        }
        let mut index = BTreeMap::new();
        let mut tensors = Vec::new();
        for f in &files {
            for t in &f.tensors {
                if index.insert(t.name.clone(), tensors.len()).is_some() {
                    return bad(format!("duplicate tensor {}", t.name));
                }
                tensors.push(t.clone());
            }
        }
        if let Some(n) = files[0]
            .kv
            .get("split.tensors.count")
            .and_then(Value::as_u64)
            && n != tensors.len() as u64
        {
            return bad(format!(
                "split.tensors.count {n} but {} tensors",
                tensors.len()
            ));
        }
        Ok(Model {
            files,
            index,
            tensors,
        })
    }

    /// Metadata of the first shard (the one that carries the model metadata).
    pub fn kv(&self, key: &str) -> Option<&Value> {
        self.files[0].kv.get(key)
    }
    pub fn kv_u64(&self, key: &str) -> Result<u64> {
        self.kv(key)
            .and_then(Value::as_u64)
            .ok_or_else(|| Error::Format(format!("missing integer key {key}")))
    }
    pub fn kv_f64(&self, key: &str) -> Result<f64> {
        self.kv(key)
            .and_then(Value::as_f64)
            .ok_or_else(|| Error::Format(format!("missing float key {key}")))
    }
    pub fn kv_str(&self, key: &str) -> Result<&str> {
        self.kv(key)
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Format(format!("missing string key {key}")))
    }
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }
    /// Raw bytes of a tensor (mmapped; pages are read on first touch).
    pub fn data(&self, t: &TensorInfo) -> &[u8] {
        let f = &self.files[t.shard];
        let start = (f.data_offset + t.offset) as usize;
        &f.mmap[start..start + t.n_bytes() as usize]
    }
    /// Reads `dst.len()` bytes of a tensor from byte `off` with a plain file read (through the page
    /// cache). From a cold cache this is several times faster than touching [`Model::data`]: a page
    /// fault reads one read-ahead window (512 KB) at a time, which loaded the model at 0.54 GB/s (TODO
    /// L7) on a drive that delivers 6.7 GB/s. Calls on different `lane`s may run at the same time.
    pub fn read_at(
        &self,
        t: &TensorInfo,
        off: u64,
        dst: &mut [u8],
        lane: usize,
    ) -> std::io::Result<()> {
        use std::os::unix::fs::FileExt;
        assert!(
            off + dst.len() as u64 <= t.n_bytes(),
            "{}: read out of bounds",
            t.name
        );
        let f = &self.files[t.shard];
        f.lanes[lane % f.lanes.len()].read_exact_at(dst, f.data_offset + t.offset + off)
    }
    /// Reads a tensor's bytes into the page cache on a detached thread (plain sequential reads of the
    /// file; `MADV_WILLNEED` is capped at the device's read-ahead size and loaded 0.2 of 10.7 GiB). The
    /// tensor's mmapped rows then cost no disk read on first touch.
    pub fn prefetch(&self, t: &TensorInfo) {
        let f = &self.files[t.shard];
        let (path, off, end) = (
            f.path.clone(),
            f.data_offset + t.offset,
            f.data_offset + t.offset + t.n_bytes(),
        );
        std::thread::spawn(move || {
            let _ = prefetch_file(&path, off, end);
        });
    }
    /// [`Model::prefetch`] on the calling thread: returns after every byte is in the page cache. Used by
    /// the server before it serves the first request, so the table is never read lazily per row.
    pub fn prefetch_sync(&self, t: &TensorInfo) -> std::io::Result<u64> {
        let f = &self.files[t.shard];
        prefetch_file(
            &f.path,
            f.data_offset + t.offset,
            f.data_offset + t.offset + t.n_bytes(),
        )
    }
    /// Pins the shard that holds `t` in RAM (`mlock` of its whole mapping: what is not cached yet is
    /// read, and memory pressure cannot evict it afterwards). Meant for the n-gram table, which is its
    /// shard. Fails with the OS error when `RLIMIT_MEMLOCK` is too small.
    pub fn lock(&self, t: &TensorInfo) -> std::io::Result<()> {
        self.files[t.shard].mmap.lock()
    }
    /// Undoes [`Model::lock`]: the pages are ordinary page cache again.
    pub fn unlock(&self, t: &TensorInfo) -> std::io::Result<()> {
        self.files[t.shard].mmap.unlock()
    }
    /// Raw bytes of rows `[r0, r0 + n)` of a tensor viewed as a 2-D matrix of `row_len` columns.
    pub fn rows(&self, t: &TensorInfo, r0: u64, n: u64) -> &[u8] {
        assert!(
            r0 + n <= t.n_rows(),
            "{}: rows {r0}+{n} out of {}",
            t.name,
            t.n_rows()
        );
        let rb = t.ty.row_bytes(t.row_len()) as usize;
        let d = self.data(t);
        &d[r0 as usize * rb..(r0 + n) as usize * rb]
    }
}

/// Plain sequential reads of `[off, end)` of `path` through the page cache, 4 MiB at a time.
fn prefetch_file(path: &Path, mut off: u64, end: u64) -> std::io::Result<u64> {
    use std::os::unix::fs::FileExt;
    let file = File::open(path)?;
    let mut buf = vec![0u8; 4 << 20];
    let mut done = 0u64;
    while off < end {
        let n = buf.len().min((end - off) as usize);
        match file.read_at(&mut buf[..n], off) {
            Ok(0) => break,
            Ok(k) => {
                off += k as u64;
                done += k as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(done)
}
