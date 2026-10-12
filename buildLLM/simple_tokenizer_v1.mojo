from std.python import Python


def main() raises:
    var FILE_PATH = "the-verdict.txt"
    # urllib.request.urlretrieve(url, FILE_PATH)

# ----------------- 处理文本 -----------------
    var raw_text: String
    with open(FILE_PATH, "r") as f:
        raw_text = f.read()
    # This is equivalent to Python's `import numpy as np`
    var re = Python.import_module("re")

    # Now use numpy as if writing in Python
    var preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
    var preprocessed2 = [item.strip() for item in preprocessed if item.strip()]
   
    # print(preprocessed2[:30])

struct SimpleTokenizerV1:
    var str_to_int: Dict[String, Int]
    var int_to_str: Dict[Int, String]

    def __init__(out self, vocab: Dict[String, Int]):
        self.str_to_int = vocab.copy()
        self.int_to_str = Dict[Int, String]()
        for item in vocab.items():
            self.int_to_str[item.value] = item.key

    def encode(self, text: String) raises:
        var re = Python.import_module("re")
        var preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        var preprocessed2 = [
          item.strip() for item in preprocessed if item.strip()
        ]
        # var ids = [self.str_to_int[s] for s in preprocessed2]
        # print(self.int_to_str)
        # return ids