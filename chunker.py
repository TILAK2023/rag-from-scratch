import re
from typing import Optional, Callable

# =========================================================
# version one of what i tried  char level chunker (first attempt)
# just cut text every chunk_size characters, try not to cut any wrord in the middle 
# a word in half by walking back to the nearest space


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:

    if (overlap >= chunk_size):
        return ["overlap should be smaller than chunk_size"]

    #----------------------------------------------
    # normal preprocessing

    # 1. Replace newlines with spaces
    processed_text = text.replace("\n", " ")
    processed_text = text.replace("\n\n", " ")

    # 2. Clean up any accidental spaces
    while "  " in processed_text:
        processed_text = processed_text.replace("  ", " ")

    processed_text = processed_text.strip()
    #----------------------------------------------

    chunk_list = []
    start = 0
    text_len = len(processed_text)

    while start < text_len:

        if start + chunk_size >= text_len:
            chunk_list.append(processed_text[start:])
            break

        end = start + chunk_size

        if end < text_len and processed_text[end] != " ":
            while end > start and processed_text[end] != " ":
                end = end - 1

            # if a word is itself longer than chunk_size, just hard cut
            if start == end:
                end = start + chunk_size

        chunk = processed_text[start:end].strip()
        chunk_list.append(chunk)

        start = end - overlap
        if start > 0 and processed_text[start-1] != " " and processed_text[start] != " ":
            while start > 0 and processed_text[start-1] != " ":
                start = start - 1

        # remove empty chunks
        chunk_list_final = [chunk for chunk in chunk_list if chunk]

    return chunk_list_final


# =========================================================
# v2 - sentence level chunker
# problem with v1: it cuts mid sentence sometimes even after
# the word-boundary fix, doesn't respect actual sentence
# meaning. so split on sentences instead using nltk, then
# group sentences together until we hit max_chunk_size
# =========================================================

# from nltk.tokenize import sent_tokenize
#
# def get_char_count(chunk: list[str]) -> int:
#     return sum(len(sent) for sent in chunk)
#
# def chunk_text_by_sentences(
#     text: str,
#     max_chunk_size: int = 500,
#     overlap_sentences: int = 1
# ) -> list[list[str]]:
#
#     # Step 1: sentence tokenize
#     sentences = sent_tokenize(text)
#
#     # Step 2: expand oversized sentences using the char chunker from v1
#     expanded_sentences = []
#
#     for sentence in sentences:
#         if len(sentence) > max_chunk_size:
#             char_chunks = chunk_text(sentence, chunk_size=max_chunk_size, overlap=0)
#             expanded_sentences.extend(char_chunks)
#         else:
#             expanded_sentences.append(sentence)
#
#     # Step 3: group sentences together greedily until size limit
#     chunk_list = [expanded_sentences[0]]
#     i = 1
#     j = 0
#
#     while i < len(expanded_sentences):
#         if len(expanded_sentences[i]) + len(chunk_list[j]) < max_chunk_size:
#             chunk_list[j] = chunk_list[j] + " " + expanded_sentences[i]
#         else:
#             chunk_list.append(expanded_sentences[i])
#             j = j + 1
#         i = i + 1
#
#     return chunk_list

# this worked better than v1 but still has a problem: sentence
# boundaries are not the only thing that matters. a document has
# paragraphs, then lines, then sentences, then words as a natural
# hierarchy. hardcoding "sentence" as the only split level breaks
# down for things like headers, bullet lists, code blocks etc.
# so the next version generalizes this into a separator hierarchy
# instead of one fixed level.


# =========================================================
# version 3: recursive chunker (final version)
# try splitting on the biggest separator first (paragraph),
# only fall down to the next separator (line, sentence, word,
# char) if a piece is still too big after splitting.
# also runs a merge pass after splitting because recursing
# alone leaves a lot of undersized chunks sitting next to
# each other near separator boundaries.
# =========================================================

def chunk_recursive(
    text: str,
    chunk_size: int = 500,
    separators: Optional[list[str]] = None,
    start: int = 0,
    chunk_lis: Optional[list] = None,
    length_function: Callable = len,         # wwe can swap for tiktoken anytime
    is_separator_regex: bool = False,        # treat separators as regex, in case user provides separators as regex format
) -> list[str]:

    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]
    if chunk_lis is None:
        chunk_lis = []

    if not text:
        return chunk_lis

    # base case
    if length_function(text) <= chunk_size:
        chunk_lis.append(text)
        return chunk_lis

    #### find first separator that actually exists in text, skip useless ones
    separator = separators[-1]

    for i, s in enumerate(separators[start:], start=start):
        pattern = s if is_separator_regex else re.escape(s)  # if pattern is regex then keep it, or else escape it (so that it is not the special char)
        if s == "" or re.search(pattern, text):
            separator = s
            break
    ####

    # split
    if separator:
        pattern = separator if is_separator_regex else re.escape(separator)
        pieces = re.split(pattern, text)
        # reattach separator to preserve meaning (period, header markers etc)
        if separator and not separator.isspace():
            pieces = [p + separator.rstrip() for p in pieces[:-1]] + [pieces[-1]]
            # rstrip is basically removing all the white spaces in front of that separator
    else:
        # char fallback, hard cut
        for i in range(0, length_function(text), chunk_size):
            chunk_lis.append(text[i:i + chunk_size])
        return chunk_lis

    # each level storage for merging, before appending the universal list
    temp_chunks = []

    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue

        if length_function(piece) > chunk_size:
            local_chunks = []
            chunk_recursive(
                piece,
                chunk_size=chunk_size,
                separators=separators,
                start=separators.index(separator) + 1 if separator in separators else len(separators),
                chunk_lis=local_chunks,
                length_function=length_function,
                is_separator_regex=is_separator_regex,
            )
            temp_chunks.extend(local_chunks)
        else:
            temp_chunks.append(piece)

    merged = merge_chunks(temp_chunks, chunk_size, length_function)
    chunk_lis.extend(merged)
    return chunk_lis


def merge_chunks(
    chunk_lis: list,
    chunk_size: int = 500,
    length_function: Callable = len,
) -> list[str]:
    # this is the part that fixes the leftover small chunks problem.
    # after recursion, a lot of pieces near separator boundaries end
    # up way smaller than chunk_size. just walk through once and glue
    # neighbors together as long as they still fit.

    if not chunk_lis:
        return []

    return_lis = [chunk_lis[0]]
    i = 1
    j = 0

    while i < len(chunk_lis):
        current = chunk_lis[i]
        last = return_lis[j]

        if length_function(last) + length_function(current) + 1 <= chunk_size:
            return_lis[j] = last + " " + current
        else:
            return_lis.append(current)
            j += 1

        i += 1

    return return_lis


def add_overlap(
    chunk_list: list[str],
    overlap: int = 0,
) -> list[str]:

    if overlap <= 0 or len(chunk_list) <= 1:
        return chunk_list

    overlapped = [chunk_list[0]]
    prev = 0

    for _ in chunk_list:
        if prev + 1 == len(chunk_list):
            break

        prev_chunk = chunk_list[prev]
        next_chunk = chunk_list[prev + 1]

        if overlap <= len(prev_chunk):
            tail = prev_chunk[-overlap:]
            # dont want to cut a word in half at the start of the tail
            if tail and tail[0] != " ":
                space_idx = tail.find(" ")
                if space_idx != -1:
                    tail = tail[space_idx + 1:]
            overlapped.append(tail.strip() + " " + next_chunk)
        else:
            overlapped.append(prev_chunk + " " + next_chunk)

        prev += 1

    return overlapped


def recursive_chunker(
    text: str,
    chunk_size: int = 500,
    separators: Optional[list[str]] = None,
    overlap: int = 0,
    min_chunk_size: int = 10,
    length_function: Callable = len,
    is_separator_regex: bool = False,
) -> list[str]:

    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    if not text or not text.strip():
        return []

    chunks = chunk_recursive(
        text=text,
        chunk_size=chunk_size,
        separators=separators,
        start=0,
        chunk_lis=[],
        length_function=length_function,
        is_separator_regex=is_separator_regex,
    )

    # filter tiny useless chunks
    chunks = [c for c in chunks if length_function(c) >= min_chunk_size]

    if overlap > 0:
        chunks = add_overlap(chunks, overlap)

    return chunks
