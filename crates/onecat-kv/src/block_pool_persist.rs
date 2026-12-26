// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3 — prefix-cache persistence sidecar impls for `PagedKvPool` (task P1 port).
// Split out to keep `block_pool.rs` inside its LOC governance cap; every item touched
// here is already `pub(crate)` in the host module.

use anyhow::{Result, bail};

use crate::block_pool::PagedKvPool;
use crate::unified_radix::{ROOT_ID, RadixPathRecord};

impl PagedKvPool {
    /// Snapshots all unpinned resident L1 prefix paths (root-to-leaf) for persistence.
    pub fn persist_snapshot_l1(&self) -> Vec<RadixPathRecord> {
        self.radix.snapshot_for_persist()
    }

    /// Reserves `n` free physical blocks for an L1 restore. If allocation fails, every block
    /// reserved so far is released back to the pool before the error is returned.
    pub fn persist_reserve_blocks(&mut self, n: usize) -> Result<Vec<i32>> {
        let mut reserved = Vec::with_capacity(n);
        for logical_idx in 0..n {
            match self.alloc_block_for_logical(logical_idx) {
                Ok(phys_id) => reserved.push(phys_id),
                Err(err) => {
                    for phys_id in reserved {
                        self.release_block(phys_id);
                    }
                    return Err(err);
                }
            }
        }
        Ok(reserved)
    }

    /// Releases physical blocks reserved for a restore that will not be adopted.
    pub fn persist_release_blocks(&mut self, blocks: &[i32]) {
        for &phys_id in blocks {
            self.release_block(phys_id);
        }
    }

    /// Adopts restored L1 `(keys, blocks)` into the RadixTree, marks newly adopted blocks
    /// `in_radix`, and releases the restore reservation on them. Blocks made redundant by an
    /// already-resident prefix are released back to the free pool; adopting an already-resident
    /// path again is idempotent.
    pub fn persist_adopt_l1(&mut self, keys: &[u64], blocks: &[i32]) -> Result<()> {
        if keys.is_empty() || keys.len() != blocks.len() {
            bail!(
                "persist_adopt_l1 requires non-empty equal-length keys ({}) and blocks ({})",
                keys.len(),
                blocks.len()
            );
        }
        for &phys_id in blocks {
            if phys_id < 0 || self.blocks.get(phys_id as usize).is_none() {
                bail!("persist_adopt_l1 block id {phys_id} is out of range");
            }
        }
        let (end_node, adopted, canonical) =
            self.radix
                .insert_from_canonical(Some(ROOT_ID), keys, blocks, false);
        if end_node.is_none() {
            bail!("persist_adopt_l1 failed to adopt keys into the RadixTree");
        }
        let mut duplicates = Vec::new();
        for (idx, &phys_id) in blocks.iter().enumerate() {
            if adopted[idx] {
                if let Some(blk) = self.blocks.get_mut(phys_id as usize) {
                    blk.in_radix = true;
                }
                self.release_block(phys_id);
            } else if canonical[idx] != phys_id {
                duplicates.push(phys_id);
            }
        }
        for phys_id in duplicates {
            self.release_block(phys_id);
        }
        Ok(())
    }
}
