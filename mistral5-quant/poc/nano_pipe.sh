set -x
cd /workspace; B=llama.cpp/build/bin; BASE=nano-out/Mistral-5-Nano-bf16-mxfp4.gguf; IM=nano-out/nano.imatrix; O=nano-out
cat data/wiki.train.raw > data/calib.txt; head -c 4000000 data/code.txt >> data/calib.txt
[ -f $IM ] || $B/llama-imatrix -m $BASE -f data/calib.txt -o $IM -ngl 99 -t 32 -c 1024 --chunks 200 > logs/n-imatrix.log 2>&1
for s in wiki code; do f=$([ $s = wiki ] && echo wiki.test.raw || echo code.test.txt)
  [ -f $O/kl-$s.dat ] || $B/llama-perplexity -m $BASE -f data/$f -ngl 99 -t 32 -c 1024 --chunks 20 -fa on --kl-divergence-base $O/kl-$s.dat > logs/n-klbase-$s.log 2>&1; done
mk () { n=$1; shift; [ -f $O/$n.gguf ] || $B/llama-quantize --allow-requantize --imatrix $IM "$@" $BASE $O/$n.gguf Q8_0 64 > logs/n-q-$n.log 2>&1; ls -la $O/$n.gguf; }
mk mxfp4  --tensor-type ffn_up_exps=mxfp4 --tensor-type ffn_down_exps=mxfp4
mk iq3s   --tensor-type ffn_up_exps=iq3_s --tensor-type ffn_down_exps=iq3_s
mk iq2m   --tensor-type ffn_up_exps=iq2_m --tensor-type ffn_down_exps=iq2_m
mk iq2xxs --tensor-type ffn_up_exps=iq2_xxs --tensor-type ffn_down_exps=iq2_xxs
for v in mxfp4 iq3s iq2m iq2xxs; do for s in wiki code; do
  echo "== $v $s"; $B/llama-perplexity -m $O/$v.gguf -ngl 99 -t 32 -c 1024 --chunks 20 -fa on --kl-divergence-base $O/kl-$s.dat --kl-divergence 2>&1 | grep -E "Mean PPL\(Q\)|Mean PPL\(base\)|Mean    KLD|99.0%   KLD|Same top"; done; done
echo NANO_DONE
