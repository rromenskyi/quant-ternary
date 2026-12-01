import json, os
T = "/usr/local/lib/python3.12/dist-packages/comfyui_workflow_templates_json/templates/"
O = "/workspace/runpod-slim/ComfyUI/user/default/workflows/"
os.makedirs(O, exist_ok=True)
jobs = {
  "image_ming_image_01_design_t2i": ("01 Ming-Image 0.2 Design - text to image", {
      "ming_image_0.1_design_int8_convrot": "ming_image_0.2_design_bf16",
      "ming_image_0.1_ling_mini_2.0_int8_convrot": "ming_image_0.2_ling_mini_2.0_int8_convrot",
      "Ming Image 0.1": "Ming Image 0.2"}, 8),
  "image_flux3_klein_distilled_t2i": ("02 FLUX.3 Image Klein (distilled, fast) - text to image", {
      "flux3-image-klein-int8-convrot": "flux3-image-klein-bf16", "qwen3vl_4b_int8_convrot": "qwen3vl_4b_bf16"}, 1),
  "image_flux3_klein_t2i": ("03 FLUX.3 Image Klein (base) - text to image", {
      "flux3-image-klein-base-int8-convrot": "flux3-image-klein-base-bf16", "qwen3vl_4b_int8_convrot": "qwen3vl_4b_bf16"}, 1),
  "image_hidream_o1": ("04 HiDream-O1-Image (full) - text to image", {}, None),
  "image_hidream_o1_dev": ("05 HiDream-O1-Image (dev, fast) - text to image", {
      "hidream_o1_image_dev_fp8_scaled": "hidream_o1_image_dev_bf16"}, None),
  "image_z_image_turbo": ("06 Z-Image Turbo - text to image", {}, None),
  "video_ltx2_5_t2v": ("11 LTX-2.5 - text to video (with sound)", {
      "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot": "ltx-2.5-22b-distilled-transformer-bf16",
      "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot": "gemma4-12b-with-proj-ltx-2.5-bf16"}, None),
  "video_ltx2_5_i2v": ("12 LTX-2.5 - image to video (with sound)", {
      "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot": "ltx-2.5-22b-distilled-transformer-bf16",
      "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot": "gemma4-12b-with-proj-ltx-2.5-bf16"}, None),
  "video_wan2_2_14B_t2v": ("13 Wan 2.2 14B - text to video", {}, None),
  "video_wan2_2_14B_i2v": ("14 Wan 2.2 14B - image to video", {}, None),
}
for t, (name, rep, switch_idx) in jobs.items():
    s = open(T + t + ".json").read()
    for a, b in rep.items():
        s = s.replace(a, b)
    d = json.loads(s)
    if switch_idx is not None:  # prompt upsampler (a Qwen LLM) off
        for n in d["nodes"]:
            if len(n["type"]) == 36:
                n["widgets_values"][switch_idx] = False
    json.dump(d, open(O + name + ".json", "w"))
    print("wrote", name)
