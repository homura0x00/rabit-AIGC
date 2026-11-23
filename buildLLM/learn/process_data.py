import urllib.request
import re

import tiktoken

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
# print(all_words)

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

# 引入特殊词元，用于划分LLM已知与未知的边界（未学习到的）

all_tokens = sorted(list(set(preprocessed)))
all_tokens.extend(["<|endoftext|>", "<|unk|>"])
vocab = {token: integer for integer, token in enumerate(all_tokens)}
# print(len(vocab.items()))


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


text1 = "Hello, do you like tea?"
text2 = "In the sunlit terraces of the palace."
text = " <|endoftext|> ".join((text1, text2))
# print(text)
# tokenizer = SimpleTokenizerV2(vocab)
# print(tokenizer.encode(text))

tokenizer = tiktoken.get_encoding("gpt2")
# text = (
#  "Hello, do you like tea? <|endoftext|> In the sunlit terraces"
#  "of someunknownPlace."
# )
# integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
# print(integers)
# strings = tokenizer.decode(integers)
# print(strings)

enc_text = tokenizer.encode(raw_text)
# print(len(enc_text))
enc_sample = enc_text[50:]
context_size = 4
x = enc_sample[:context_size]
y = enc_sample[1 : context_size + 1]
print(f"x: {x}")
print(f"y:      {y}")

for i in range(1, context_size + 1):
    context = enc_sample[:i]
    desired = enc_sample[i]
    print(context, "---->", desired)

for i in range(1, context_size + 1):
    context = enc_sample[:i]
    desired = enc_sample[i]
    print(tokenizer.decode(context), "---->", tokenizer.decode([desired]))
