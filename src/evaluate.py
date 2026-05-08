"""
Evaluation Script for RLVER Multi-Dimensional Reward Models.

Two evaluation methods:
  1. SAGE Multi-turn Evaluation — Full multi-turn conversations scored by SAGE
  2. EmpatheticDialogues Benchmark — Standard empathetic response quality eval

No external data is downloaded at runtime. The EmpatheticDialogues dataset
must be pre-cached via scripts/download_models.sh before running offline.

Usage:
    python -m src.evaluate --config configs/baseline.yaml --checkpoint outputs/baseline/final_model
"""

import os
import json
import logging
import argparse
from pathlib import Path

import yaml
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from .sage_simulator import LocalLLM, SAGESimulator
from .rewards import (
    compute_empathy_score_detailed,
    compute_length_penalty,
)
from .dataset import load_profiles, SYSTEM_PROMPT_THINK, SYSTEM_PROMPT_NO_THINK
from .train_grpo import extract_response_text

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_trained_model(base_model_name: str, checkpoint_path: str, device: str = "cuda"):
    """Load the base model with LoRA adapter merged."""
    logger.info(f"Loading base model: {base_model_name}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    if checkpoint_path and Path(checkpoint_path).exists():
        logger.info(f"Loading LoRA adapter from: {checkpoint_path}")
        model = PeftModel.from_pretrained(model, checkpoint_path)
        model = model.merge_and_unload()

    model.eval()
    return model, tokenizer


@torch.no_grad()
def generate_response(model, tokenizer, messages: list, max_new_tokens: int = 512,
                      temperature: float = 0.7) -> str:
    """Generate a response from the trained agent model."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=temperature > 0,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
    )
    generated = outputs[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation Method 1: SAGE Multi-turn Conversation
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_sage_multiturn(
    model, tokenizer, sage_llm: LocalLLM,
    test_profiles: list, max_turns: int = 5,
    use_think: bool = False,
) -> dict:
    """
    Run full multi-turn conversations with SAGE simulator and measure
    final emotion points. Uses local data only (test_profile.jsonl).

    Returns:
        Dict with aggregate metrics and per-conversation details.
    """
    system_prompt = SYSTEM_PROMPT_THINK if use_think else SYSTEM_PROMPT_NO_THINK
    results = []

    for idx, profile in enumerate(test_profiles):
        logger.info(f"Evaluating profile {idx + 1}/{len(test_profiles)}: {profile['id'][:8]}...")

        sim = SAGESimulator(sage_llm, profile, initial_emo_point=30)

        # Get opening message
        if "first_talk" in profile:
            user_msg = profile["first_talk"]
            sim.history.append({"role": "user", "content": user_msg,
                                "thinking": "", "emotion-point": 30, "planning": {}})
        else:
            user_msg = sim.get_opening_message()

        conversation = [{"turn": 0, "role": "user", "content": user_msg}]
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]

        emo_trajectory = [sim.emo_point]

        for turn in range(max_turns):
            # Agent generates response
            agent_response = generate_response(model, tokenizer, messages)
            visible_response = extract_response_text(agent_response)
            conversation.append({
                "turn": turn + 1, "role": "assistant",
                "content": visible_response,
            })
            messages.append({"role": "assistant", "content": agent_response})

            # SAGE evaluates and generates next user message
            user_reply, emo_point, emo_state, is_done = sim.step(visible_response)
            emo_trajectory.append(emo_point)

            conversation.append({
                "turn": turn + 1, "role": "user",
                "content": user_reply, "emo_point": emo_point,
                "emo_state": emo_state,
            })
            messages.append({"role": "user", "content": user_reply})

            if is_done:
                logger.info(f"  Conversation ended at turn {turn + 1} "
                            f"(state={emo_state}, emo={emo_point})")
                break

        result = {
            "profile_id": profile["id"],
            "final_emo_point": sim.emo_point,
            "final_emo_state": sim.emo_state,
            "num_turns": len(conversation) // 2,
            "emo_trajectory": emo_trajectory,
            "conversation": conversation,
            "empathy_details": [
                compute_empathy_score_detailed(c["content"])
                for c in conversation if c["role"] == "assistant"
            ],
        }
        results.append(result)
        logger.info(f"  Final: emo_point={sim.emo_point}, state={sim.emo_state}, "
                     f"turns={result['num_turns']}")

    # Aggregate metrics
    emo_points = [r["final_emo_point"] for r in results]
    metrics = {
        "mean_emo_point": np.mean(emo_points),
        "std_emo_point": np.std(emo_points),
        "median_emo_point": np.median(emo_points),
        "success_rate": np.mean([1 if e >= 70 else 0 for e in emo_points]),
        "failure_rate": np.mean([1 if e <= 10 else 0 for e in emo_points]),
        "mean_turns": np.mean([r["num_turns"] for r in results]),
        "num_profiles": len(results),
    }
    logger.info(f"SAGE Eval: {json.dumps(metrics, indent=2)}")

    return {"metrics": metrics, "results": results}


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation Method 2: EmpatheticDialogues Benchmark
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_empathetic_dialogues(
    model, tokenizer, max_samples: int = 200,
    use_think: bool = False,
) -> dict:
    """
    Evaluate on the EmpatheticDialogues dataset (Rashkin et al., 2019).
    Measures response quality metrics: empathy markers, coherence, diversity.

    Loads from local CSV file (downloaded by scripts/download_models.sh).
    No internet or HuggingFace datasets library needed at runtime.
    """
    import csv
    ed_path = os.path.join("data", "empathetic_dialogues_test.csv")
    if not os.path.exists(ed_path):
        logger.warning(f"EmpatheticDialogues CSV not found at {ed_path}")
        logger.warning("Skipping. Run scripts/download_models.sh to download it.")
        return {"error": "CSV not found", "metrics": {}}

    try:
        samples = []
        with open(ed_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                samples.append(row)
        logger.info(f"Loaded {len(samples)} EmpatheticDialogues test samples from CSV")
    except Exception as e:
        logger.warning(f"Could not read EmpatheticDialogues CSV: {e}")
        return {"error": str(e), "metrics": {}}

    system_prompt = SYSTEM_PROMPT_THINK if use_think else SYSTEM_PROMPT_NO_THINK
    indices = np.random.choice(len(samples), min(max_samples, len(samples)), replace=False)
    results = []

    for i, idx in enumerate(indices):
        sample = samples[int(idx)]
        context = sample.get("utterance", sample.get("context", ""))
        if not context:
            continue

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": context},
        ]
        response = generate_response(model, tokenizer, messages, max_new_tokens=256)
        visible = extract_response_text(response)

        empathy_detail = compute_empathy_score_detailed(visible)
        length_score = compute_length_penalty(visible)

        results.append({
            "context": context,
            "response": visible,
            "empathy_detail": empathy_detail,
            "length_score": length_score,
            "response_length": len(visible),
        })

        if (i + 1) % 50 == 0:
            logger.info(f"  EmpatheticDialogues: {i + 1}/{len(indices)}")

    if not results:
        return {"metrics": {}, "results": []}

    # Aggregate
    metrics = {
        "mean_empathy_total": np.mean([r["empathy_detail"]["total"] for r in results]),
        "mean_length": np.mean([r["response_length"] for r in results]),
        "mean_length_score": np.mean([r["length_score"] for r in results]),
        "num_samples": len(results),
    }
    for cat in ["validation", "emotional_support", "active_listening",
                "perspective_taking", "constructive"]:
        metrics[f"mean_empathy_{cat}"] = np.mean(
            [r["empathy_detail"].get(cat, 0) for r in results])

    logger.info(f"EmpatheticDialogues Eval: {json.dumps(metrics, indent=2)}")
    return {"metrics": metrics, "results": results}


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="RLVER Evaluation")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to trained LoRA checkpoint")
    parser.add_argument("--output_dir", type=str, default="eval_results")
    parser.add_argument("--eval_sage", action="store_true", help="Run SAGE multi-turn eval")
    parser.add_argument("--eval_empathetic", action="store_true",
                        help="Run EmpatheticDialogues eval")
    parser.add_argument("--eval_all", action="store_true", help="Run all evaluations")
    parser.add_argument("--max_test_profiles", type=int, default=50)
    parser.add_argument("--max_turns", type=int, default=5)
    args = parser.parse_args()

    config = load_config(args.config)
    os.makedirs(args.output_dir, exist_ok=True)

    # Load trained model
    model_name = config["model"]["name"]
    model, tokenizer = load_trained_model(model_name, args.checkpoint)
    use_think = config.get("training", {}).get("use_think", False)

    # Load SAGE LLM (only if running SAGE eval)
    sage_llm = None
    if args.eval_sage or args.eval_all:
        sage_cfg = config["sage"]
        sage_llm = LocalLLM(
            model_name_or_path=sage_cfg["model_name"],
            load_in_4bit=sage_cfg.get("load_in_4bit", True),
            max_new_tokens=sage_cfg.get("max_new_tokens", 1024),
            temperature=sage_cfg.get("temperature", 0.5),
        )

    # Load test profiles
    test_profile_path = config["data"].get("test_profiles",
                                            config["data"]["train_profiles"].replace("train", "test"))
    test_profiles = load_profiles(test_profile_path)[:args.max_test_profiles]
    logger.info(f"Loaded {len(test_profiles)} test profiles")

    all_results = {}

    # ── Eval 1: SAGE Multi-turn ──
    if args.eval_sage or args.eval_all:
        logger.info("=" * 60)
        logger.info("Running SAGE Multi-turn Evaluation")
        logger.info("=" * 60)
        sage_results = evaluate_sage_multiturn(
            model, tokenizer, sage_llm, test_profiles,
            max_turns=args.max_turns, use_think=use_think)
        all_results["sage_multiturn"] = sage_results
        with open(os.path.join(args.output_dir, "sage_results.json"), "w") as f:
            json.dump(sage_results, f, ensure_ascii=False, indent=2, default=str)

    # ── Eval 2: EmpatheticDialogues ──
    if args.eval_empathetic or args.eval_all:
        logger.info("=" * 60)
        logger.info("Running EmpatheticDialogues Evaluation")
        logger.info("=" * 60)
        ed_results = evaluate_empathetic_dialogues(
            model, tokenizer, use_think=use_think)
        all_results["empathetic_dialogues"] = ed_results
        with open(os.path.join(args.output_dir, "empathetic_dialogues_results.json"), "w") as f:
            json.dump(ed_results, f, ensure_ascii=False, indent=2, default=str)

    # ── Summary ──
    summary = {}
    for eval_name, eval_data in all_results.items():
        if "metrics" in eval_data:
            summary[eval_name] = eval_data["metrics"]
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"\nFinal Summary:\n{json.dumps(summary, indent=2)}")
    logger.info(f"Results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()