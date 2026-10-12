import urllib.request
import re

# ----------------- 爬取文本数据集 -----------------

# url = ("https://raw.githubusercontent.com/rasbt/"
#  "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
#  "the-verdict.txt")

FILE_PATH = "the-verdict.txt"
# urllib.request.urlretrieve(url, FILE_PATH)

# ----------------- 处理文本 -----------------

with open(FILE_PATH, "r", encoding="utf-8") as f:
    raw_text = f.read()

# print(f"Total number of character: {len(raw_text)}")
# print(raw_text[:99])

# ----------------- 学习如何使用re库清洗数据 -----------------
text = "Hello, world. This is a test."
# 按空格分割字符
# result = re.split(r'(\s)', text)
# >>> ['Hello,', ' ', 'world.', ' ', 'This', ' ', 'is', ' ', 'a', ' ', 'test.']

# 空白字符（\s）、逗号和句号（[,.]）
# result = re.split(r'([,.]|\s)', text)
# >>> ['Hello', ',', '', ' ', 'world', '.', '', ' ', 'This', ' ', 'is', ' ', 'a', ' ', 'test', '.', '']

# 处理冗余空格
# result = [item for item in result if item.strip()]

# 最终过滤, 筛选出词元
preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
preprocessed = [item.strip() for item in preprocessed if item.strip()]
# print(len(preprocessed))
# print(preprocessed[:30])

# ----------------- 词元处理：将词元转换为词元ID -----------------
all_words = sorted(set(preprocessed))
vocab_size = len(all_words)
print(all_words)

# 创建词汇表
vocab = {token: integer for integer, token in enumerate(all_words)}
# for i, item in enumerate(vocab.items()):
#    print(item)
#    if i >= 50:
#       break


# 实现简单的文本分词器
class SimpleTokenizerV1:
    def __init__(self, vocab) -> None:
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])

        text = re.sub(r'\s+([,.?!"()\'])', r"\1", text)
        return text


tokenizer = SimpleTokenizerV1(vocab)
text = """"It's the last he painted, you know," 
 Mrs. Gisburn said with pardonable pride."""
ids = tokenizer.encode(text)
# print(ids)


class SimpleTokenizerV2:
    def __init__(self, vocab) -> None:
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        preprocessed = [
            item if item in self.str_to_int else "<|unk|>" for item in preprocessed
        ]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.:;?!"()\'])', r"\1", text)
        return text

