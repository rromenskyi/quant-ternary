export PATH=/tmp/.local/bin:$PATH
pip install -q --user huggingface_hub hf_xet 2>/dev/null
export HF_TOKEN=$(cat /w/hf/token) HF_HOME=/tmp/hfhome
R=roman220220/LTX-2.5-GGUF; G=/w/gguf/ltx
up() { for i in 1 2 3; do hf upload $R "$1" "$2" > /tmp/up.err 2>&1 && { echo "UP $2"; return; }; sleep 30; done; echo "FAIL $2: $(tail -2 /tmp/up.err | tr '\n' ' ')"; }
for t in q8_0 q4_K; do up $G/gemma4-12b-with-proj-ltx-2.5-$t-normf32.gguf gemma4-12b-with-proj-ltx-2.5-$t.gguf; done
for t in q8_0 q6_K q5_K q4_K q3_K; do up $G/ltx-2.5-22b-distilled-$t-normf32.gguf ltx-2.5-22b-distilled-$t.gguf; done
rm -f /w/hf/token; echo LTX_UPLOAD_DONE
