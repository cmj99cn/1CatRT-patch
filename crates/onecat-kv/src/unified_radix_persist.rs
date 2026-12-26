// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3 — prefix-cache persistence sidecar for unified_radix.
// Child module of `unified_radix`: same-module privacy lets these `impl` blocks touch private
// fields; split out to keep the host file inside the V2 LOC governance cap.

#![allow(unused_imports)]
use super::*;

impl UnifiedRadixCache {
    /// Captures every unpinned root-to-leaf resident prefix path for persistence, expanding
    /// compressed edges into full key/block sequences. Any node with `lock_ref != 0` and its
    /// subtree are skipped. Shared internal prefixes may repeat across leaf paths.
    pub fn snapshot_for_persist(&self) -> Vec<RadixPathRecord> {
        let mut records = Vec::new();
        for nid in 1..self.nodes.len() {
            let Some(leaf) = self.node(nid) else {
                continue;
            };
            if leaf.lock_ref != 0 || !leaf.children.is_empty() {
                continue;
            }
            let last_tick = leaf.last_access_tick;
            let mut chunks: Vec<(&[u64], &[i32])> = Vec::new();
            let mut cur = nid;
            let mut blocked = false;
            while cur != ROOT_ID {
                let Some(node) = self.node(cur) else {
                    blocked = true;
                    break;
                };
                if node.lock_ref != 0 {
                    blocked = true;
                    break;
                }
                chunks.push((&node.keys, &node.blocks));
                match node.parent {
                    Some(parent) => cur = parent,
                    None => {
                        blocked = true;
                        break;
                    }
                }
            }
            if blocked {
                continue;
            }
            let total: usize = chunks.iter().map(|(keys, _)| keys.len()).sum();
            let mut keys = Vec::with_capacity(total);
            let mut blocks = Vec::with_capacity(total);
            for (chunk_keys, chunk_blocks) in chunks.into_iter().rev() {
                keys.extend_from_slice(chunk_keys);
                blocks.extend_from_slice(chunk_blocks);
            }
            records.push(RadixPathRecord {
                keys,
                blocks,
                last_tick,
            });
        }
        records
    }

    /// Adopts restored `(keys, blocks)` into the tree from the root without pinning the path.
    /// Existing prefixes are reused (no duplicate blocks) and an already-resident path is a
    /// no-op aside from its LRU/hit bookkeeping. Returns the end node on success.
    pub fn adopt_for_persist(&mut self, keys: &[u64], blocks: &[i32]) -> Option<NodeId> {
        if keys.is_empty() || keys.len() != blocks.len() {
            return None;
        }
        let (end_node, _, _) = self.insert_from_canonical(Some(ROOT_ID), keys, blocks, false);
        end_node
    }
}
