# Gemma4-Colab-Lab

Run a Gemma 4 E4B Instruct benchmark on a Google Colab GPU by pressing **Run workflow** in GitHub Actions. The GitHub runner orchestrates the job; model inference runs on the Colab GPU runtime, not on the GitHub runner.

## What it does

1. GitHub Actions installs Google's official Colab CLI.
2. It authenticates to Colab using a Google Application Default Credentials (ADC) file stored as a GitHub Actions secret.
3. It requests a Colab T4 runtime.
4. It installs the inference packages on that remote runtime and loads `google/gemma-4-E4B-it` in 4-bit NF4 mode.
5. It streams generated text and benchmark status into the Actions log.
6. It reports generated tokens, generation time, and tokens/second.
7. The Colab CLI tears down the temporary runtime after the run. Results are uploaded as a GitHub Actions artifact.

## One-time authentication setup

The workflow deliberately does **not** store Google credentials in this repository.

You need a user ADC JSON credential with the Colab scopes. On a trusted computer or Google Cloud Shell where you can complete Google's sign-in flow:

```bash
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```

The command creates the ADC file at:

- Linux/macOS: `~/.config/gcloud/application_default_credentials.json`

Encode that file as one Base64 string:

```bash
base64 -w 0 ~/.config/gcloud/application_default_credentials.json
```

On macOS, use `base64 < ~/.config/gcloud/application_default_credentials.json | tr -d '\n'`.

In this repository, open **Settings → Secrets and variables → Actions → New repository secret**:

- Name: `COLAB_ADC_JSON_B64`
- Secret: paste the Base64 output.

Never paste the credential into a source file, issue, commit, or Actions log. Do not share it in chat. If the credential is exposed, revoke it and create a new one.

## Run a benchmark

1. Open the repository's **Actions** tab.
2. Select **Gemma 4 Colab GPU Benchmark**.
3. Press **Run workflow**.
4. Keep the default Arabic prompt or enter another prompt, then start the run.
5. Open the run to watch progress and generated text.
6. When finished, download the `gemma4-colab-results` artifact. It contains `colab-run.log` and, on success, `latest.json`.

## Model and hardware notes

- Model: `google/gemma-4-E4B-it` (instruction-tuned Gemma 4 E4B).
- Runtime request: Colab T4.
- Loading mode: 4-bit NF4 quantization to reduce VRAM use.
- Gemma 4 support requires a recent Transformers release; this project installs `transformers>=5.10.1`.
- T4 availability is controlled by Google Colab and is not guaranteed. Free-tier GPU access, quotas, session duration, and available hardware can change. A request can fail if no T4 is available or the account has reached its usage limits.
- The first run downloads model files and installs packages, so it will take longer than later steps. The workflow creates a fresh temporary runtime for each run.
- This is an inference benchmark, not a fine-tuning workflow.

## Files

- `run_gemma.py` — remote inference and token-speed measurement.
- `config.yml` — model/runtime/benchmark defaults.
- `.github/workflows/gemma-test.yml` — manual GitHub Actions workflow.
- `results/` — generated logs and JSON results (downloaded as an Actions artifact).

## References

- [Google Colab CLI](https://github.com/googlecolab/google-colab-cli)
- [Gemma 4 E4B Instruct model](https://huggingface.co/google/gemma-4-E4B-it)
- [Gemma 4 documentation](https://github.com/google-gemma/docs)
