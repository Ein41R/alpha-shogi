#Slices long sfen binary files into smaller files for training
import os

from util.sfenParser import Parser
from util.logger import configure_logger
from util.logger import logger

INPUT_FILEPATH = "data/"
SPLIT_SIZES = [1000, 5000, 10000, 20000, 50000]
LIMIT_SLICES = 3
OUTPUT_FILEPATH = "data/slices/"

def empty_dir(path):
    for filename in os.listdir(path):
        os.remove(os.path.join(path, filename))

if __name__ == "__main__":
    configure_logger("DEBUG")
    parser = Parser()

    # Clear the output directory before slicing
    empty_dir(OUTPUT_FILEPATH)

    for filename in os.listdir(INPUT_FILEPATH):
        if filename.endswith(".bin"):
            logger.DEBUG(f"Parsing {filename}")

            parsefile = parser.parseFile(os.path.join(INPUT_FILEPATH, filename))
            record_count = len(parsefile)
            logger.DEBUG(f"Total records in {filename}: {record_count}")

            split_index = 0
            for index, entry in enumerate(parsefile):
                logger.INFO(f"Writing record {index + 1}/{record_count} to {filename}_Split{split_index}.bin")
                with open(f"{OUTPUT_FILEPATH}{filename}_Split{split_index}.bin", "ab") as f:
                    f.write(entry)
                if (index + 1) % SPLIT_SIZES[1] == 0:
                    split_index += 1
                ###remove this line if no limit!
                if split_index >= LIMIT_SLICES:
                    break