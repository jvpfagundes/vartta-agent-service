import re
import unicodedata

# Aceita a resposta curta ao lembrete: "1", "2" ou "3" (opcionalmente com "opção",
# ponto/exclamação ou emoji de tecla 1️⃣/2️⃣/3️⃣), palavras curtas de cancelamento/
# reagendamento, ou qualquer mensagem curta contendo confirmação ("confirmo", "confirmar",
# "confirmado", "confirmada", "confirmadíssimo", "confirmamos") desde que não seja
# pergunta, negação, incerteza ou pedido de alteração.
_CHOICE_RE = re.compile(r"^(?:opca?o\s*)?([123])(?:\ufe0f?\u20e3)?\s*[.!]?\s*$")

_CONFIRM_MAX_CHARS = 80
_CONFIRM_MAX_WORDS = 10
_CONFIRM_KEYWORD_RE = re.compile(
    r"\b(?:confirmo|confirmar|confirmad[oa]|confirmadissim[oa]|confirmamos)\b"
)
_CONFIRM_SHORT_AFFIRM_RE = re.compile(
    r"^(?:(?:oi+|ola+|opa|bom dia|boa tarde|boa noite|tudo bem|td bem)(?:\s*[,.:!;?\-]+\s*|\s+))*"
    r"(?:sim|ok|okay)"
    r"(?:(?:\s*[,.:!;?\-]+\s*|\s+)(?:sim|ok|okay|obg|obgd[oa]?|obrigad[oa]|muito obrigad[oa]|valeu|vlw|por favor|pfv))*"
    r"(?:\s*[^\w\s?]+)*$"
)
_CONFIRM_BLOCKERS_RE = re.compile(
    r"\?\s*[^\w\s?]*$"
    r"|\b(?:nao|n|nem|nunca|jamais|sem)\b"
    r"|\b(?:talvez|depois|ainda|acho|provavelmente)\b"
    r"|\b(?:mais tarde|se der|vou ver|vamos ver|preciso ver|tenho que ver)\b"
    r"|\b(?:posso|preciso|devo|quando|onde|qual|quais|quem|porque|por que)\b"
    r"|\bcomo\s+(?:faco|fazer|confirmar|confirmo|funciona)\b"
    r"|\b(?:mas|porem|entretanto|contudo|so que|outro|outra|mudar|trocar|alterar)\b"
    r"|\b(?:cancel\w*|remarc\w*|reagend\w*|atras\w*)\b"
)
_CANCEL_WORDS_RE = re.compile(
    r"^(?:(?:opca?o\s*)?(?:2(?:\ufe0f?\u20e3)?|dois)\s*[-:.,e]*\s*)?"
    r"(?:cancelar|cancelo|cancelad[oa])(?:\s*[.!]+)?$"
)
_RESCHEDULE_WORDS_RE = re.compile(
    r"^(?:(?:opca?o\s*)?(?:3(?:\ufe0f?\u20e3)?|tres)\s*[-:.,e]*\s*)?"
    r"(?:reagendar|reagendo|remarcar|remarco)(?:\s*[.!]+)?$"
)


def _normalize_word(text: str) -> str:
    stripped = unicodedata.normalize("NFKD", (text or "").strip().lower())
    no_accents = "".join(ch for ch in stripped if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", no_accents)


def _is_confirm_message(normalized: str) -> bool:
    if len(normalized) > _CONFIRM_MAX_CHARS or len(normalized.split()) > _CONFIRM_MAX_WORDS:
        return False
    if _CONFIRM_BLOCKERS_RE.search(normalized):
        return False
    return bool(
        _CONFIRM_KEYWORD_RE.search(normalized)
        or _CONFIRM_SHORT_AFFIRM_RE.match(normalized)
    )


def parse_reminder_choice(text: str) -> str | None:
    """Devolve "1" (confirmar), "2" (cancelar) ou "3" (reagendar) se a mensagem for só essa
    resposta; senão None."""
    normalized = _normalize_word(text or "")
    if not normalized:
        return None

    match = _CHOICE_RE.match(normalized)
    if match:
        return match.group(1)

    if _is_confirm_message(normalized):
        return "1"
    if _CANCEL_WORDS_RE.match(normalized):
        return "2"
    if _RESCHEDULE_WORDS_RE.match(normalized):
        return "3"

    return None
