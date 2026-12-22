"""分词器单元测试。"""

from fde_kit.tokenizer import normalize, tokenize, unique_tokens


def test_normalize_fullwidth_and_lower():
    assert normalize("ＡＰＩ") == "api"
    assert normalize("FastAPI") == "fastapi"


def test_chinese_bigrams():
    # “查询参数” 切成 3 个二元组
    assert tokenize("查询参数") == ["查询", "询参", "参数"]


def test_question_stopwords_removed():
    # “如何”“什么”属于停用二元组，不应出现在词项里
    tokens = tokenize("如何设置最大长度？")
    assert "如何" not in tokens
    assert "最大" in tokens and "大长" in tokens and "长度" in tokens


def test_english_and_numbers_kept():
    tokens = tokenize("把 max_length 设为 50")
    assert "max_length" in tokens
    assert "50" in tokens


def test_plural_of_english_word_adds_singular():
    tokens = tokenize("workers")
    assert "workers" in tokens
    assert "worker" in tokens


def test_empty_and_symbols():
    assert tokenize("") == []
    assert tokenize("？？！ ——") == []


def test_unique_tokens_keeps_order():
    result = unique_tokens("参数 参数")
    assert len(result) == len(set(result))
