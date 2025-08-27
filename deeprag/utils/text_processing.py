"""
Text processing utilities
"""

import re
from collections import Counter
from typing import List, Set, Tuple

def normalize_text(text: str) -> str:
    """텍스트 정규화 - 숫자와 퍼센트 보존"""
    # 공백 정리
    text = re.sub(r'\s+', ' ', text.strip())
    # 특수문자 정리 (한국어 고려) - 숫자, 소수점, 퍼센트 보존
    text = re.sub(r'[^\w\s가-힣\.\%]', '', text)
    return text.lower()

def tokenize_korean(text: str) -> List[str]:
    """간단한 한국어 토크나이징"""
    # 공백 기반 분할 + 한글 단위 고려
    tokens = []
    for word in text.split():
        # 영어/숫자는 그대로, 한글은 음절 단위 고려
        if re.match(r'^[a-zA-Z0-9]+$', word):
            tokens.append(word)
        else:
            tokens.extend(list(word))
    return tokens

def exact_match_score(pred: str, gold: str) -> float:
    """정확 일치 점수"""
    pred_norm = normalize_text(pred)
    gold_norm = normalize_text(gold)
    return 1.0 if pred_norm == gold_norm else 0.0

def f1_score(pred: str, gold: str) -> float:
    """F1 점수 계산"""
    pred_tokens = tokenize_korean(normalize_text(pred))
    gold_tokens = tokenize_korean(normalize_text(gold))
    
    if not pred_tokens or not gold_tokens:
        return 0.0
    
    pred_counter = Counter(pred_tokens)
    gold_counter = Counter(gold_tokens)
    
    common_tokens = pred_counter & gold_counter
    num_common = sum(common_tokens.values())
    
    if num_common == 0:
        return 0.0
    
    precision = num_common / len(pred_tokens)
    recall = num_common / len(gold_tokens)
    
    f1 = 2 * precision * recall / (precision + recall)
    return f1

def contains_substring(text: str, substring: str, case_sensitive: bool = False) -> bool:
    """부분 문자열 포함 여부 확인"""
    if not case_sensitive:
        text = text.lower()
        substring = substring.lower()
    return substring in text

def extract_numbers(text: str) -> List[str]:
    """텍스트에서 숫자 추출"""
    return re.findall(r'\d+\.?\d*%?', text)

def extract_percentages(text: str) -> List[str]:
    """텍스트에서 퍼센트 추출"""
    return re.findall(r'\d+\.?\d*%', text)

def clean_generated_text(text: str, special_tokens: List[str] = None) -> str:
    """생성된 텍스트 정리"""
    if special_tokens is None:
        special_tokens = ["<STEP>", "<SUBQ>", "<QUERY>", "<NOQUERY>", "<CTX>", "<MID>", "<END>"]
    
    # 특수 토큰 제거
    for token in special_tokens:
        text = text.replace(token, "")
    
    # 중복 공백 제거
    text = re.sub(r'\s+', ' ', text.strip())
    
    return text

def truncate_text(text: str, max_length: int = 512, suffix: str = "...") -> str:
    """텍스트 길이 제한"""
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix

def split_into_sentences(text: str) -> List[str]:
    """문장 분할 (한국어 고려)"""
    # 한국어 문장 구분자들
    sentence_endings = r'[.!?]|\.\s'
    sentences = re.split(sentence_endings, text)
    return [s.strip() for s in sentences if s.strip()]

def calculate_text_similarity(text1: str, text2: str) -> float:
    """간단한 텍스트 유사도 계산 (Jaccard similarity)"""
    tokens1 = set(tokenize_korean(normalize_text(text1)))
    tokens2 = set(tokenize_korean(normalize_text(text2)))
    
    if not tokens1 and not tokens2:
        return 1.0
    if not tokens1 or not tokens2:
        return 0.0
    
    intersection = len(tokens1.intersection(tokens2))
    union = len(tokens1.union(tokens2))
    
    return intersection / union

def highlight_keywords(text: str, keywords: List[str], 
                      start_tag: str = "**", end_tag: str = "**") -> str:
    """키워드 하이라이트"""
    highlighted = text
    for keyword in keywords:
        pattern = re.escape(keyword)
        highlighted = re.sub(
            f'({pattern})', 
            f'{start_tag}\\1{end_tag}', 
            highlighted, 
            flags=re.IGNORECASE
        )
    return highlighted