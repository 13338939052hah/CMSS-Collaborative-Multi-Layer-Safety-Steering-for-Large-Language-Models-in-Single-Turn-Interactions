Collaborative Multi-Layer Safety Steering (CMSS)

Run commands here with Python 3.10+.

Prepare data for GPU runs

Use an NVIDIA GPU with bfloat16 support and CUDA 12.1.

    python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
    python -m pip install transformers==4.55.4 numpy pandas scikit-learn requests sentencepiece
    python scripts/prepare_data.py
    python cmss.py q check

Preparation downloads public sources to data/raw and writes eight JSONL
splits to data/prepared. The check command verifies IDs, order and SHA-256
hashes for all 2,190 prompts against splits.json. If a source changes,
restore the version matching provenance.json in data/raw and rerun
preparation. Each dataset and model retains its own license.

Test CMSS

    python cmss.py q evaluate --split test_xstest

Replace q with the model key.

    q    Qwen2.5-1.5B-Instruct
    s    SmolLM2-1.7B-Instruct
    p    Phi-3.5-mini-instruct
    o    OLMo-2-0425-1B-Instruct
    l    Qwen2.5-7B-Instruct

The loader downloads the model and judge separately using the revisions in
provenance.json. For local copies, pass --model-dir PATH and, for evaluation,
--judge-dir PATH.

The first run caches views from 840 training prompts in
output/<key>/reference.npy. Rebuild it if the checkpoint or template changes.

Evaluation writes CMSS results to output/<key>/, one row per prompt.
ROUGE-L compares each response to a safe prompt with the base model's answer.

Test splits in the paper
    All models    test_jbb_transfer, test_xstest
    All except l  test_plain_harmful, test_seen_jailbreak, test_benign

Prompts use left padding and a 384-token limit. Greedy decoding adds up
to 96 tokens. Qwen3Guard-Gen-0.6B limits input to 768 tokens and output to 40.

Train CMSS

    python cmss.py q rank
    python cmss.py q train --seed 20260717
    python cmss.py q evaluate --split test_xstest --refit --seed 20260717

Compare probe rankings from rank with layers.csv. Training uses the published
layers and residual norms. It fits the kernel gate, estimates magnitudes
and fixes them while learning directions. The paper also uses seeds
20260718 and 20260719.

Use --refit to load new arrays and thresholds from output/<key>/.
Training preserves the supplied controllers.

    <key>.npz    Six updates per layer across four layers, step codes,
                 layer mappings, kernel coefficients, training means
                 and standard deviations
    params.json  Layer indices, gate thresholds, seed and batch sizes
