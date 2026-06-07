#!/usr/bin/env python3
import csv
import glob
import re
import sys

SIZES = {
    "im01.ppm": (292, 320),
    "im02.ppm": (600, 400),
    "im03.ppm": (800, 600),
    "im04.ppm": (6000, 4000),
    "im05.ppm": (12000, 8000),
}

PARTITIONS = {
    "im01.ppm": 1,
    "im02.ppm": 1,
    "im03.ppm": 2,
    "im04.ppm": 8,
    "im05.ppm": 16,
}

def parse_file(path):
    text = open(path, "r", encoding="utf-8", errors="ignore").read()
    kind = "cuda" if "CUDA experiment" in text or "with CUDA" in text else "serial"
    cases = []
    blocks = re.split(r"=+\n", text)
    for block in blocks:
        image_match = re.search(r"Image:\s*(?:\S*/)?(im\d+\.ppm)", block)
        if not image_match:
            image_match = re.search(r"Imatge:\s*(?:\S*/)?(im\d+\.ppm)", block)
        if not image_match:
            continue
        image = image_match.group(1)
        total_matches = re.findall(r"([0-9]+\.[0-9]+) seconds elapsed$", block, re.MULTILINE)
        conv_match = re.search(r"([0-9]+\.[0-9]+) seconds elapsed for make the convolution", block)
        block_match = re.search(r"Block:\s*(\d+)x(\d+)", block)
        if not block_match:
            block_x_match = re.search(r"BlockX\s*:\s*(\d+)", block)
            block_y_match = re.search(r"BlockY\s*:\s*(\d+)", block)
            if block_x_match and block_y_match:
                block_match = (block_x_match, block_y_match)
        if total_matches:
            block_x = ""
            block_y = ""
            if block_match:
                if isinstance(block_match, tuple):
                    block_x = block_match[0].group(1)
                    block_y = block_match[1].group(1)
                else:
                    block_x = block_match.group(1)
                    block_y = block_match.group(2)
            cases.append({
                "kind": kind,
                "image": image,
                "block_x": block_x,
                "block_y": block_y,
                "total_s": float(total_matches[-1]),
                "convolution_s": float(conv_match.group(1)) if conv_match else "",
            })
    return cases

def main():
    paths = sys.argv[1:] or glob.glob("*.o*")
    serial_times = {}
    cuda_cases = {}

    for path in paths:
        for case in parse_file(path):
            if case["kind"] == "serial":
                serial_times[case["image"]] = case["total_s"]
            else:
                block_x = case["block_x"] or "16"
                block_y = case["block_y"] or "16"
                cuda_cases[(case["image"], block_x, block_y)] = case

    if not cuda_cases:
        for image in SIZES:
            cuda_cases[(image, "16", "16")] = {
                "image": image,
                "block_x": "16",
                "block_y": "16",
                "total_s": "",
                "convolution_s": "",
            }

    rows = []
    for (image, block_x, block_y), case in sorted(cuda_cases.items()):
        width, height = SIZES[image]
        serial_total = serial_times.get(image, "")
        cuda_total = case["total_s"]
        speedup = ""
        efficiency = ""
        if serial_total != "" and cuda_total != "":
            speedup_value = serial_total / cuda_total
            speedup = f"{speedup_value:.6f}"
            efficiency = f"{speedup_value:.6f}"
        rows.append({
            "image": image,
            "width": width,
            "height": height,
            "partitions": PARTITIONS[image],
            "block_x": block_x,
            "block_y": block_y,
            "threads_per_block": int(block_x) * int(block_y),
            "serial_total_s": serial_total,
            "cuda_total_s": cuda_total,
            "cuda_convolution_s": case["convolution_s"],
            "speedup": speedup,
            "efficiency": efficiency,
        })

    with open("results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "image", "width", "height", "partitions", "block_x", "block_y", "threads_per_block",
            "serial_total_s", "cuda_total_s", "cuda_convolution_s",
            "speedup", "efficiency",
        ])
        writer.writeheader()
        writer.writerows(rows)

    print("Wrote results.csv")

if __name__ == "__main__":
    main()
