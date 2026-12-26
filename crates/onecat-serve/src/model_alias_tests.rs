// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Unit tests for served model aliases.

use super::served_model_cards;

#[test]
fn models_endpoint_lists_official_name_and_local_model_alias() {
    let aliases = vec!["local-model".to_string()];
    let cards = served_model_cards(
        "Qwen4-35B-A3B",
        &aliases,
        &[],
        1_700_000_000,
        1_048_576,
        vec!["text", "image"],
    );
    let ids: Vec<&str> = cards.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids, vec!["Qwen4-35B-A3B", "local-model"]);
    assert_eq!(cards[1].max_model_len, 1_048_576);
    assert_eq!(cards[1].input_modalities, vec!["text", "image"]);
}

#[test]
fn models_endpoint_without_aliases_keeps_single_card() {
    let cards = served_model_cards(
        "Qwen4-35B-A3B",
        &[],
        &[],
        1_700_000_000,
        1_048_576,
        vec!["text"],
    );
    let ids: Vec<&str> = cards.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids, vec!["Qwen4-35B-A3B"]);
}
