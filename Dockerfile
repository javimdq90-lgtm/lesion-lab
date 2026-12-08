# Hosted demo image: CPU only, model baked in, public mode on port 7860.
FROM python:3.11-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu

COPY --chown=user pyproject.toml README.md ./
COPY --chown=user lesion ./lesion
RUN pip install --no-cache-dir --user .

ARG MODEL=Qwen/Qwen3-0.6B
ENV LESION_MODEL=$MODEL
RUN python -c "import os; from transformers import AutoTokenizer as T, AutoModelForCausalLM as M; m=os.environ['LESION_MODEL']; T.from_pretrained(m); M.from_pretrained(m)"
ENV HF_HUB_OFFLINE=1

EXPOSE 7860
CMD ["sh", "-c", "lesion --public --device cpu --port ${PORT:-7860} --model $LESION_MODEL"]
