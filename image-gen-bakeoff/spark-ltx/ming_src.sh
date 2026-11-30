export PATH=/tmp/.local/bin:$PATH
pip install -q huggingface_hub hf_xet 2>/dev/null
export HF_TOKEN=$(cat /w/hf/token) HF_HOME=/w/.hfcache
cd /w/ming-src
hf download Comfy-Org/Ming-Image text_encoders/ming_image_0.1_ling_mini_2.0_bf16.safetensors --local-dir comfy > /dev/null 2>&1 && echo "OK comfy 0.1 bf16" || echo "FAIL comfy"
for v in 0.1 0.2; do d=v0${v#0.}
  hf download inclusionAI/Ming-Image-$v-Design connector/model-00001-of-00002.safetensors connector/model-00002-of-00002.safetensors mlp/model.safetensors mllm/tokenizer.json --local-dir $d > /dev/null 2>&1 && echo "OK $d" || echo "FAIL $d"
done
rm -rf /w/.hfcache; echo MING_SRC_DONE
