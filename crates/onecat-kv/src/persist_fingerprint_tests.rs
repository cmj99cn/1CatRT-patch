// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM — Unit tests for the prefix-cache persist fingerprint (`persist::fingerprint`).

use super::testutil::TestDir;
use super::*;

use std::fs;

fn sample_fingerprint_config() -> FingerprintConfig {
    FingerprintConfig {
        kv_codec: "fp16".to_string(),
        max_context: 32_768,
        block_size: 16,
        tp_size: 4,
        pp_size: 1,
        mtp_steps: 4,
        spec_dynamic: true,
        hicache_cpu_gb: 0.0,
        enable_prefix_cache: true,
        schedule_policy: "lpm".to_string(),
        radix_eviction_policy: "state_cost".to_string(),
        hybrid_checkpoints_level: "fork_endpoint".to_string(),
        enable_cudagraph: true,
    }
}

#[test]
fn weights_fingerprint_detects_same_size_content_swap() {
    let dir = TestDir::new("fingerprint-swap");
    let size = 4 * 1024 * 1024;
    let mut bytes = vec![0u8; size];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = (index % 251) as u8;
    }
    // Rewrite the same path so path identity cannot carry the difference.
    let path = dir.path().join("weights.bin");
    fs::write(&path, &bytes).unwrap();
    let before_fp = weights_fingerprint(&[(Role::MainWeights, &path)]).unwrap();
    let before_len = fs::metadata(&path).unwrap().len();

    // Middle sample point, outside both the first and last 1 MiB windows.
    let middle_swap_offset = 1024 * 1024 + (2 * 1024 * 1024) / 8 + 128;
    assert!(middle_swap_offset > 1024 * 1024);
    assert!(middle_swap_offset < size - 1024 * 1024);
    bytes[middle_swap_offset] ^= 0xff;
    fs::write(&path, &bytes).unwrap();

    let after_fp = weights_fingerprint(&[(Role::MainWeights, &path)]).unwrap();
    assert_eq!(
        before_len,
        fs::metadata(&path).unwrap().len(),
        "the swapped file must have identical size"
    );
    assert_ne!(
        before_fp, after_fp,
        "same-size content swap at a middle sample point must change the fingerprint"
    );
}

#[test]
fn weights_fingerprint_stable_across_calls() {
    let dir = TestDir::new("fingerprint-stable");
    let small = dir.path().join("tokenizer.json");
    let large = dir.path().join("model.safetensors");
    fs::write(&small, b"tiny tokenizer payload").unwrap();
    fs::write(&large, vec![7u8; 3 * 1024 * 1024]).unwrap();
    let files = [
        (Role::MainWeights, large.as_path()),
        (Role::Tokenizer, small.as_path()),
    ];

    let first = weights_fingerprint(&files).unwrap();
    let second = weights_fingerprint(&files).unwrap();
    assert_eq!(first, second, "fingerprint must be stable across calls");
}

#[test]
fn config_fingerprint_covers_kv_codec_and_topology() {
    let base = sample_fingerprint_config();
    let base_fp = config_fingerprint(&base);

    let mut codec = base.clone();
    codec.kv_codec = "int8".to_string();
    let codec_fp = config_fingerprint(&codec);

    let mut tp = base.clone();
    tp.tp_size = 8;
    let tp_fp = config_fingerprint(&tp);

    let mut context = base.clone();
    context.max_context = 65_536;
    let context_fp = config_fingerprint(&context);

    let fingerprints = [base_fp, codec_fp, tp_fp, context_fp];
    for i in 0..fingerprints.len() {
        for j in (i + 1)..fingerprints.len() {
            assert_ne!(
                fingerprints[i], fingerprints[j],
                "config fingerprints {i} and {j} must differ"
            );
        }
    }
}

#[test]
fn build_fingerprint_differs_for_different_backend_bytes() {
    let dir = TestDir::new("fingerprint-build");
    let exe = dir.path().join("onecat-test-exe");
    // Rewrite the same .so path (same size) so only content bytes can differ.
    let lib = dir.path().join("lib.so");
    fs::write(&exe, b"fake executable bytes").unwrap();
    fs::write(&lib, b"backend bytes version A").unwrap();
    let fp_a = build_fingerprint(&lib, &exe).unwrap();

    fs::write(&lib, b"backend bytes version B").unwrap();
    assert_eq!(
        fs::metadata(&lib).unwrap().len(),
        b"backend bytes version A".len() as u64,
        "the swapped backend library must have identical size"
    );
    let fp_b = build_fingerprint(&lib, &exe).unwrap();
    assert_ne!(
        fp_a, fp_b,
        "different backend library bytes must produce different build fingerprints"
    );
}

#[test]
fn combined_fingerprint_changes_when_any_part_changes() {
    let w = 0x1111_2222_3333_4444_5555_6666_7777_8888;
    let c = 0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0001;
    let b = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;

    let base = combine(w, c, b);
    assert_eq!(base, combine(w, c, b), "combine must be deterministic");
    assert_ne!(base, combine(w ^ 1, c, b), "weights part must matter");
    assert_ne!(base, combine(w, c ^ 1, b), "config part must matter");
    assert_ne!(base, combine(w, c, b ^ 1), "build part must matter");
}
