#!/usr/bin/env python3
"""
DefectVision CLI — Prototype Inspector (heuristic, no trained model)
Usage:
    python cli/inspect_cli.py --image samples/impeller_defecto_crack.png --output inspection_result.png
"""

import argparse
import sys
import os
import numpy as np
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.heuristic_heatmap import HeuristicHeatmap
from backend.model import DefectClassifier

# Terminal ANSI Colors
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
RESET = "\033[0m"

def main():
    parser = argparse.ArgumentParser(description="DefectVision Studio CLI Inspector (prototype, heuristic)")
    parser.add_argument("--image", required=True, help="Path to input image file")
    parser.add_argument("--output", default="annotated_output.jpg", help="Path to save annotated inspection image")
    parser.add_argument("--alpha", type=float, default=0.6, help="Heatmap overlay opacity (0.0 - 1.0)")
    args = parser.parse_args()

    print(f"\n{BOLD}{CYAN}=================================================================={RESET}")
    print(f"{BOLD}{CYAN}      DEFECTVISION STUDIO — PROTOTYPE INSPECTOR (HEURISTIC)      {RESET}")
    print(f"{BOLD}{CYAN}=================================================================={RESET}\n")

    if not os.path.exists(args.image):
        print(f"{RED}Error: Input image not found: {args.image}{RESET}")
        sys.exit(1)

    print(f"[*] Reading image: {args.image}")
    try:
        pil_img = Image.open(args.image).convert("RGB")
        rgb = np.array(pil_img)
    except Exception as e:
        print(f"{RED}Error: Could not decode image: {e}{RESET}")
        sys.exit(1)

    classifier = DefectClassifier()
    explainer = HeuristicHeatmap()

    print(f"[*] Applying luminance/variance heuristic...")
    res = classifier.predict(rgb)

    print(f"[*] Generating heuristic heatmap...")
    explanation = explainer.heuristic_heatmap(rgb)

    verdict = res["prediction"]
    conf = res["confidence"] * 100
    latency = res["latency_ms"]
    hotspot = explanation["peak_hotspot"]

    print("\n" + "-"*60)
    if verdict == "def_defectuoso":
        print(f"VERDICT:       {BOLD}{RED}[ FAIL ] — DEFECT DETECTED{RESET}")
        print(f"HEURISTIC SCORE: {RED}{conf:.2f}%{RESET}")
        print(f"SEVERITY:      {RED}n/d (the heuristic does not measure severity){RESET}")
    else:
        print(f"VERDICT:       {BOLD}{GREEN}[ PASS ] — CONFORME (OK){RESET}")
        print(f"HEURISTIC SCORE: {GREEN}{conf:.2f}%{RESET}")
        print(f"SEVERITY:      {GREEN}n/d{RESET}")

    print(f"HEURISTIC TIME:{CYAN} {latency:.2f} ms{RESET}")
    print(f"HEATMAP PEAK: {YELLOW} (x={hotspot[0]}, y={hotspot[1]}){RESET}")
    print("-"*60 + "\n")

    # Save output
    out_pil = Image.fromarray(explanation["annotated_image"])
    out_pil.save(args.output)
    print(f"{GREEN}✓ Annotated image successfully saved to: {args.output}{RESET}\n")

if __name__ == "__main__":
    main()
