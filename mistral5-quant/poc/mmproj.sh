cd /workspace/llama.cpp
export OMP_NUM_THREADS=4
python3 convert_hf_to_gguf.py ../m/nano --mistral-format --mmproj --outtype q8_0 --outfile /workspace/nano-out/mmproj-Mistral-5-Nano-Q8_0.gguf
echo MMPROJ_DONE
