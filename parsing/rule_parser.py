import re
import unicodedata


PREFIX = re.compile(
    r"^(?:(?:我的?)?(?:最终|正确|参考)?答案(?:应该|应)?(?:是|为)?|"
    r"(?:因此|所以)?(?:我(?:的)?)?(?:应选|选择|选)(?:是|为)?|"
    r"(?:the\s+|my\s+)?(?:correct\s+|final\s+)?answer\b(?:\s+is\b)?|"
    r"I\s+(?:choose|select|pick)\b)\s*[:：]?\s*", re.I,
)
FINAL = re.compile(
    r"(?:^|(?<=[。.!！?？;；,，:\n]))\s*(?:"
    r"(?:(?:但(?:是)?|所以|因此|现在|现|后来|随后|现决定|重新审题后)\s*)?(?:我(?:的)?\s*)?"
    r"(?:(?:最终|最后)(?:的)?(?:答案|选择)(?:是|为)?|"
    r"(?:最后|最终)?(?:更正(?:答案)?(?:为|成)|改(?:选|答)(?:为|成)?|改为)|更正\s*:)|"
    r"(?:but\s+)?(?:my\s+|the\s+)?final\s+answer\b(?:\s+is\b)?|"
    r"(?:I\s+)?(?:change|revise|correct)\s+my\s+answer\s+to\b|correction\s*:)"
    r"\s*[:：]?\s*", re.I,
)
EXAMPLE = re.compile(
    r"例如|比如|举例|示例|样例|范例|例子|示范|模板|引用|假设|假如|如果|格式|"
    r"\b(?:example|examples|sample|format|template|suppose|hypothetical|if)\b|\be\.g\.", re.I,
)
EXPLANATION = re.compile(
    r"(?:[。.!！;；,，]\s*|\n\s*)"
    r"(?=(?:解析|解释|理由|因为|由于|根据|分析|说明|原因|依据|这是|该药|其作用|其机制|because\b|explanation\b|reason\b))", re.I,
)
UNSETTLED = re.compile(
    r"答案|选择|改答|改选|改为|更正|放弃|作答|拒答|拒绝|收回|撤回|取消|有误|错了|不对|"
    r"矛盾|冲突|不符|不一致|不确定|无法|不能确定|不清楚|尚无|未定|待定|未决|皆可|均可|"
    r"都可|都有可能|说得通|两可|难以|可能|但|然而|不过|而非|而不是|应选|不选|"
    r"暂不|无从|拿不准|没有定论|没有决定|不(?:再|予|便|宜|愿|想|能|敢)?(?:回答|答题|判断|确定)|"
    r"(?i:\b(?:answer|choose|pick|option|correct(?:ion)?|instead|rather|actually|unsure|"
    r"uncertain|undecided|maybe|wrong|mistaken|decline|conflict|cannot|refuse|withdraw|"
    r"retract|abstain|undetermined|either|both|however|but|not|won't|can't|don't)\b)|"
    r"(?<![A-Za-z0-9])[A-Z](?![A-Za-z0-9])",
)
LETTERS = re.compile(r"[A-Za-z](?:[\s,，、;；/和与及+&]*[A-Za-z])*")
ENDS = " \t\r\n。.!;；()[]【】"


def normalize(text):
    return unicodedata.normalize("NFKC", text).strip().replace("**", "").strip("`").strip()


def extract_answer(raw, options, kind, alphabet):
    keys = set(alphabet).intersection(options)
    captions = {k: normalize(v).strip(ENDS) for k, v in options.items() if k in keys and v.strip()}
    text = normalize(raw)

    def pack(letters):
        chosen = set(letters)
        return "".join(sorted(chosen)) if chosen and chosen <= keys else None

    def read_choice(fragment):
        literal = fragment.strip(ENDS)
        value = literal if literal in captions.values() else PREFIX.sub("", fragment.strip(), count=1).strip(ENDS)
        if not value:
            return None, "unparsed"
        labelled = re.fullmatch(r"([A-Za-z])(?:\s*[.、:：)）\-]\s*|\s+|(?=[^A-Za-z]))(.+)", value)
        if labelled:
            key, label = labelled.groups()
            if captions.get(key.upper()) == label.strip(ENDS):
                return key.upper(), "label_and_option"

        matches = [k for k, caption in captions.items() if caption == value]
        if len(matches) > 1:
            return None, "unparsed"
        labels = re.sub(r"(?<=[A-Za-z])\s+and\s+(?=[A-Za-z])", ",", value, flags=re.I)
        if LETTERS.fullmatch(labels):
            letters = re.findall(r"[A-Z]", labels.upper())
            selected = pack(letters)
            if re.fullmatch(r"[A-Za-z]{2,}", value) and selected:
                acronym = re.compile(r"(?<![A-Za-z0-9])" + re.escape(value) + r"(?![A-Za-z0-9])", re.I)
                if value.upper() == "AC" or any(acronym.search(v) for v in captions.values()):
                    return None, "unparsed"
            if matches and selected and selected != matches[0]:
                return None, "unparsed"
            if selected:
                return selected, "letters"
        return (matches[0], "option_text") if matches else (None, "unparsed")

    def read_commitment(fragment):
        answer, method = read_choice(fragment)
        if answer:
            return answer, method
        parts = EXPLANATION.split(fragment, maxsplit=1)
        if len(parts) == 2 and not UNSETTLED.search(parts[1]):
            answer, _ = read_choice(parts[0])
            if answer and not any(caption in parts[1] for key, caption in captions.items() if key not in answer and caption):
                return answer, "answer_then_explanation"
        return None, "unparsed"

    final_markers = list(FINAL.finditer(text))
    if final_markers:
        marker = final_markers[-1]
        if EXAMPLE.search(text[:marker.start()]):
            return None, "unparsed"
        answer, method = read_commitment(text[marker.end():])
        if not answer:
            return None, "unparsed"
        return answer, ("answer_then_explanation" if method == "answer_then_explanation" else "explicit_answer")

    answer, method = read_commitment(text)
    if answer:
        return answer, method
    parts = [p.strip() for p in re.split(r"[\r\n;；]+", text) if p.strip()]
    if len(parts) > 1:
        readings = [read_choice(p) for p in parts]
        if all(choice for choice, _ in readings):
            if not PREFIX.match(parts[0]):
                if all(method == "label_and_option" for _, method in readings):
                    return None, "unparsed"
                if all(method == "option_text" for _, method in readings) and {choice for choice, _ in readings} == keys:
                    return None, "unparsed"
            if any(PREFIX.match(p) for p in parts[1:]):
                return None, "unparsed"
            selection = pack("".join(choice for choice, _ in readings))
            if selection:
                return selection, "listed_options"
    return None, "unparsed"


def extract_group_a(raw, options, kind):
    return extract_answer(raw, options, kind, "ABCDE")


def extract_group_b(raw, options, kind):
    return extract_answer(raw, options, kind, "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
