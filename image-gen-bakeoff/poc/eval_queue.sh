#!/bin/bash
cd /root/work/eval
PY=/root/work/venv/bin/python
SD=/workspace/sdcpp/build/bin/sd-cli
until grep -q CONVERT_DONE /root/work/convert.log; do sleep 20; done
$PY eval_sdcpp.py --sd $SD --config builds.json --prompts prompts.json --out /root/work/eval/out --only flux3_klein --n 12 || echo "EVALQ_FAIL flux3"
$PY eval_sdcpp.py --sd $SD --config builds.json --prompts prompts.json --out /root/work/eval/out --only zimage_turbo --n 6 || echo "EVALQ_FAIL zimage"
until grep -q MING_CONVERT_DONE /root/work/convert_ming.log; do sleep 20; done
$PY eval_sdcpp.py --sd $SD --config builds.json --prompts prompts.json --out /root/work/eval/out --only ming02 --n 6 || echo "EVALQ_FAIL ming"
echo EVALQ_DONE
