"""Recover a single saved March review point in its original grid.

Works on a bookmark made by find_point.py or the offline finder, including
a one-collection round trip through Villa. Supply the matching restored
mesh directory. No native bindings or store required. --output regenerates
the centered CT crop directly, ignoring any automatic surface link.
"""
import argparse
from pathlib import Path

from find_point import check_options, crop_options, display
import review_pin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("point",type=Path,help="Single review point or native JSON export")
    parser.add_argument("restored",type=Path,help="Directory with the corrected March mesh")
    crop_options(parser)
    parser.set_defaults(bookmark=None)
    args = parser.parse_args()
    check_options(parser,args)
    row = review_pin.recover(review_pin.read(args.point),args.restored)
    display(row,args)


if __name__=="__main__":
    main()
