// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Filesystem capacity OS glue (`statvfs(2)` free-space probe).

use std::path::Path;

/// Free disk space (bytes) available to the current user on the filesystem containing
/// `path`, via `statvfs(2)` (`f_bavail × f_frsize`). Returns `None` on failure.
/// Pure-`std` has no stable free-space API, so the prefix-cache persist RAM/disk floor probe
/// routes through this OS-glue helper instead of adding a dependency to `onecat-engine`.
pub fn available_disk_bytes(path: &Path) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let cpath = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `cpath` is a valid NUL-terminated C string; `stat` is a valid out-pointer.
    let rc = unsafe { libc::statvfs(cpath.as_ptr(), &mut stat) };
    if rc != 0 {
        return None;
    }
    let frsize = if stat.f_frsize > 0 {
        stat.f_frsize as u64
    } else {
        stat.f_bsize as u64
    };
    Some((stat.f_bavail as u64).saturating_mul(frsize))
}
