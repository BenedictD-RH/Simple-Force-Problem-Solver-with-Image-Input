import argparse
import json

from preprocess import load_binary
from text import read_text, group_lines, text_mask
from shapes import find_arrowheads_multiscale, find_blocks, find_lines, find_pulleys
from assemble import assemble
from schema import Scene
from debug import draw_overlay


def parse(path):
    img, gray, bw = load_binary(path)

    words = read_text(gray)
    lines = group_lines(words)
    tmask = text_mask(bw.shape, words)
    bw_clean = bw.copy()
    bw_clean[tmask > 0] = 0

    pulleys = find_pulleys(bw, tmask=tmask)
    heads = find_arrowheads_multiscale(bw, tmask, circles=pulleys)
    blocks = find_blocks(bw, tmask=tmask)
    segs = find_lines(bw_clean, min_len=60)

    scene = Scene(**assemble(gray, bw_clean, heads, blocks, segs, lines, pulleys))
    return img, scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--debug", help="write a detection overlay to this path")
    ap.add_argument("--no-solve", action="store_true")
    args = ap.parse_args()

    img, scene = parse(args.image)
    if args.debug:
        draw_overlay(img, scene, args.debug)
    print(json.dumps(scene.model_dump(), indent=2))

    # if not args.no_solve:
    #     try:
    #         print("\n--- solution ---")
    #         print(solve(scene))
    #     except NotImplementedError as e:
    #         print(f"(no solver: {e})")


if __name__ == "__main__":
    main()
