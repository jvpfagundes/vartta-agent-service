import unittest

from src.application.services.reminder_choice import parse_reminder_choice


class ParseReminderChoiceTest(unittest.TestCase):
    def test_accepts_plain_and_lightly_decorated_answers(self) -> None:
        for text, expected in [
            ("1", "1"),
            ("2", "2"),
            (" 1 ", "1"),
            ("2\n", "2"),
            ("1.", "1"),
            ("2!", "2"),
            ("1\ufe0f\u20e3", "1"),
            ("2\u20e3", "2"),
            ("3", "3"),
            ("3\ufe0f\u20e3", "3"),
            ("confirmo", "1"),
            ("Confirmo!", "1"),
            ("CONFIRMAR", "1"),
            ("confirmar.", "1"),
            ("confirmado", "1"),
            ("Confirmada!", "1"),
            ("1 confirmar", "1"),
            ("1 - confirmar", "1"),
            ("1. confirmar", "1"),
            ("1 e confirmar", "1"),
            ("1\ufe0f\u20e3 confirmar", "1"),
            ("1 confirmado", "1"),
            ("um confirmar", "1"),
            ("Um confirmado", "1"),
            ("sim confirmo", "1"),
            ("Sim, confirmo!", "1"),
            ("sim confirmado", "1"),
            ("sim confirmar", "1"),
            ("Opção 1 - Confirmar", "1"),
            ("Confirmo, obg", "1"),
            ("Confirmo, obrigado!", "1"),
            ("Confirmo sim, obrigada", "1"),
            ("Confirmado 🙏", "1"),
            ("Boa tarde\nPode confirmar", "1"),
            ("Bom dia! Pode confirmar, por favor.", "1"),
            ("Oi, tudo bem? Pode confirmar", "1"),
            ("como estao? podem confirmar", "1"),
            ("Boa tarde, como vai? Pode confirmar, obg", "1"),
            ("Olá, confirmo sim!", "1"),
            ("Sim, está confirmado!", "1"),
            ("Tá confirmado, valeu", "1"),
            ("Sim\nOk\nConfirmar\nConfirmo", "1"),
            ("Confirmadíssimo!", "1"),
            ("Pode confirmar meu horário", "1"),
            ("sim", "1"),
            ("Sim!", "1"),
            ("ok", "1"),
            ("Ok.", "1"),
            ("Sim, obrigado", "1"),
            ("Boa tarde, ok!", "1"),
            ("1 - Pode confirmar", "1"),
            ("2 cancelar", "2"),
            ("2 - cancelar", "2"),
            ("dois cancelar", "2"),
            ("3 reagendar", "3"),
            ("três remarcar", "3"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(parse_reminder_choice(text), expected)

    def test_rejects_anything_else(self) -> None:
        for text in [
            "",
            "   ",
            "0",
            "4",
            "12",
            "1 2",
            "oi",
            "sim, quero agendar um corte",
            "ok?",
            "sim?",
            "quero 1 corte",
            "1 por favor",
            "11",
            "-1",
            "não confirmo",
            "nao pode confirmar",
            "pode confirmar?",
            "tá confirmado?",
            "como faço para confirmar",
            "depois confirmo",
            "preciso confirmar o valor antes",
            "confirmo mas vou chegar atrasado",
            "quero confirmar outro horário",
            None,
        ]:
            with self.subTest(text=text):
                self.assertIsNone(parse_reminder_choice(text))


if __name__ == "__main__":
    unittest.main()
