"""本地 NSFW 打分（全幅 + 人像裁剪）。

模型：``nsfw_vit_tiny_384_int8.onnx``（ViT-tiny 384, Apache-2.0,
基座 Marqo/nsfw-image-detection-384）。只在本进程做推理，不落盘画面。
"""
