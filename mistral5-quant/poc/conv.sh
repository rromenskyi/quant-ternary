cd /workspace/llama.cpp
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python3 convert_hf_to_gguf.py ../m/nano --mistral-format --outtype bf16 --outfile /workspace/nano-out/Mistral-5-Nano-bf16-mxfp4.gguf
echo CONV_DONE
