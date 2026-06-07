#!/usr/bin/env python3
import csv
import os
import sys

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib is required to generate figures.")
    print("If it is not available on the cluster, download results.csv and run this script locally.")
    sys.exit(1)

rows = []
with open("results.csv", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["serial_total_s"] and row["cuda_total_s"]:
            row["pixels"] = int(row["width"]) * int(row["height"])
            row["serial_total_s"] = float(row["serial_total_s"])
            row["cuda_total_s"] = float(row["cuda_total_s"])
            row["cuda_convolution_s"] = float(row["cuda_convolution_s"])
            row["speedup"] = float(row["speedup"])
            row["efficiency"] = float(row["efficiency"])
            row["block"] = f'{row["block_x"]}x{row["block_y"]}'
            rows.append(row)

if not rows:
    print("No complete rows found in results.csv.")
    sys.exit(1)

os.makedirs("figures", exist_ok=True)
images = sorted({row["image"] for row in rows})
blocks = sorted({row["block"] for row in rows}, key=lambda b: (int(b.split("x")[0]) * int(b.split("x")[1]), b))
labels = [image.replace(".ppm", "") for image in images]
x = range(len(images))
by_image_block = {(row["image"], row["block"]): row for row in rows}
serial_by_image = {}
for row in rows:
    serial_by_image[row["image"]] = row["serial_total_s"]

plt.figure(figsize=(7, 4))
plt.plot(x, [serial_by_image[image] for image in images], marker="o", label="Serial")
for block in blocks:
    plt.plot(x, [by_image_block[(image, block)]["cuda_total_s"] for image in images],
             marker="s", label=f"CUDA {block}")
plt.xticks(x, labels)
plt.xlabel("Problem size")
plt.ylabel("Execution time (s)")
plt.title("Execution time by image size and CUDA block")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("figures/execution_time.png", dpi=200)

plt.figure(figsize=(7, 4))
for block in blocks:
    plt.plot(x, [by_image_block[(image, block)]["speedup"] for image in images],
             marker="o", label=f"CUDA {block}")
plt.xticks(x, labels)
plt.xlabel("Problem size")
plt.ylabel("Speedup")
plt.title("CUDA speedup by image size and block")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("figures/speedup.png", dpi=200)

plt.figure(figsize=(7, 4))
for block in blocks:
    plt.plot(x, [by_image_block[(image, block)]["efficiency"] for image in images],
             marker="o", label=f"CUDA {block}")
plt.xticks(x, labels)
plt.xlabel("Problem size")
plt.ylabel("Efficiency")
plt.title("CUDA efficiency by image size and block")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("figures/efficiency.png", dpi=200)

plt.figure(figsize=(7, 4))
largest_image = images[-1]
plt.bar(blocks, [by_image_block[(largest_image, block)]["cuda_convolution_s"] for block in blocks],
        color="#4c78a8")
plt.xlabel("CUDA block size")
plt.ylabel("CUDA convolution time (s)")
plt.title(f"Block-size comparison on {largest_image}")
plt.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("figures/block_size_comparison.png", dpi=200)

print("Wrote figures/execution_time.png, figures/speedup.png, figures/efficiency.png, figures/block_size_comparison.png")
