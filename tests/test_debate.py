import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from astrix import brain as B
from astrix import debate
from astrix.personas import PERSONAS
from astrix.router import NO_LOOKUP
from astrix.turns import split_speaker, speaker_names_text


def collect(run):
    async def go():
        return [line async for line in run]
    return asyncio.run(go())


class ParseTests(unittest.TestCase):
    def test_requests(self):
        for said, topic in {
            "Debate whether I should quit my job": "I should quit my job",
            "Hey Astrix, let's debate tea or coffee?": "tea or coffee?",
            "Can you all debate: is remote work better?": "is remote work better?",
            "Let's have a debate about pineapple on pizza.": "pineapple on pizza",
            "Should I buy a bike? Debate it.": "Should I buy a bike",
            "What would Sage, Kai and Nova say about moving to Goa?": "moving to Goa?",
            "Ask everyone if I should learn guitar": "I should learn guitar",
            "Let's debate.": "", "debate it": "",
        }.items():
            self.assertEqual(debate.parse_start(said), topic, said)

    def test_misheard_requests(self):
        for said, topic in {
            "Astrix I want to date you upon. Indian Politics.": "Indian Politics",
            "I'm going to use Sage, Kai and Nova. to speak and pivot upon Indian politics. Speak aside and Q-Lens do return.": "Indian politics",
            "I want to debate upon Indian politics": "Indian politics",
            "I want Sage, Kai and Nova to discuss about cricket": "cricket",
        }.items():
            self.assertEqual(debate.parse_start(said), topic, said)
        for said in ("I want to date my friend", "My company will pivot on Monday", "Sage told me about Goa", "Are Kai and Nova friends?"):
            self.assertIsNone(debate.parse_start(said), said)
        self.assertTrue(debate.is_open("Indian politics"))
        self.assertFalse(debate.is_open("I should quit my job"))
        self.assertFalse(debate.is_open("banning phones in schools"))

    def test_not_requests(self):
        for said in ("Who won the presidential debate?", "I have a debate tomorrow", "What is a debate?",
                     "Should I start a debate club?", "What do you think about Goa?", "Tell me about the debate"):
            self.assertIsNone(debate.parse_start(said), said)

    def test_options(self):
        self.assertEqual(debate.options("tea or coffee?"), ("tea", "coffee"))
        self.assertEqual(debate.options("Should I rent or buy?"), ("rent", "buy"))
        self.assertIsNone(debate.options("Should I go or not?"))
        self.assertIsNone(debate.options("I should quit my job"))

    def test_clean_line(self):
        self.assertEqual(debate.clean_line('Kai: "Do it. Now! Third one."', 2), "Do it. Now!")
        self.assertEqual(debate.clean_line("Go for it.\nSage: No way.", 2), "Go for it.")
        self.assertEqual(debate.clean_line("Good point. But this was cut off half", 2), "Good point.")

    def test_markers(self):
        self.assertEqual(split_speaker("⟦kai⟧ Do it!"), ("kai", "Do it!"))
        self.assertEqual(split_speaker("Hello"), (None, "Hello"))
        self.assertEqual(speaker_names_text("⟦kai⟧ Do it! ⟦sage⟧ No."), "Kai: Do it! \nSage: No.")


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.count = 0

        async def complete(_messages, **_kwargs):
            self.count += 1
            return f"Argument number {self.count} right here."

        for patcher in (
            patch.object(debate.llm, "complete", new=complete),
            patch.object(B, "decide_route", new=AsyncMock(return_value=NO_LOOKUP)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.brain = B.Brain(None, None, PERSONAS["astrix"])
        self.messages = [{"role": "system", "content": "You are Astrix."}]

    def say(self, text, hear=None):
        """One turn; ``hear`` limits how many of the written lines reach the user."""
        self.messages.append({"role": "user", "content": text})
        self.messages, report = asyncio.run(self.brain.prepare_turn(self.messages))
        if not report.voices:
            return report, None
        lines = collect(report.voices.run())
        self.messages += [{"role": "assistant", "content": debate.marked(l)} for l in lines[:hear]]
        return report, lines

    def test_full_debate_order(self):
        report, lines = self.say("Debate whether I should quit my job")
        self.assertEqual([l.speaker for l in lines],
                         ["astrix", "kai", "sage", "nova", "kai", "sage", "nova", "astrix"])
        self.assertIn("Debate: I should quit my job", report.page_notes)
        report, lines = self.say("Thanks, what's your favourite colour?")
        self.assertIsNone(lines)  # back to normal chat
        self.assertTrue(any("\nSage: " in m["content"] or m["content"].startswith("Sage: ") for m in self.messages))
        self.assertFalse(any("⟦" in m["content"] for m in self.messages))

    def test_interrupt_and_take_a_side(self):
        self.say("debate tea or coffee", hear=2)  # only the intro and Kai were heard
        _, lines = self.say("I think Sage is right, coffee ruins my sleep")
        self.assertEqual([l.speaker for l in lines], ["sage", "kai", "astrix"])
        spoken = self.brain.debate.lines
        self.assertEqual([l.speaker for l in spoken], ["astrix", "kai", "user", "sage", "kai", "astrix"])

    def test_replies_know_whose_side_the_user_is_on(self):
        d = debate.Debate("tea or coffee")
        d.lines = [debate.Line("kai", "Tea is calm.", ("kai", "open"))]
        d.user_turn("I agree with Kai")
        self.assertEqual(d.plan[:2], [("kai", "backed"), ("sage", "opposed")])
        d.user_turn("Kai, you're wrong")
        self.assertEqual(d.plan[0], ("kai", "opposed"))
        d.user_turn("But what about the price?")
        self.assertEqual([kind for _, kind in d.plan], ["reply", "reply", "verdict"])

    def test_debaters_are_kept_out_of_memory(self):
        self.say("debate tea or coffee")
        self.say("I prefer chai")
        kept = debate.without_debaters(B.recent_dialogue(self.messages, turns=40))
        self.assertEqual([m["role"] for m in kept], ["user", "assistant", "user"])
        self.assertNotIn("Argument number", str(kept))

    def test_chat_events_are_not_facts(self):
        from astrix.memory import parse_extraction

        reply = '{"summary": "s", "facts": ["The user asked about Japan", "The user owns a keyboard"]}'
        self.assertEqual(parse_extraction(reply)[1], ["The user owns a keyboard"])

    def test_go_on_replays_what_was_not_heard(self):
        self.say("debate tea or coffee", hear=3)
        _, lines = self.say("Go on.")
        self.assertEqual([l.speaker for l in lines], ["nova", "kai", "sage", "nova", "astrix"])

    def test_the_rest_of_the_request_after_a_pause(self):
        self.say("Debate between English and Math.", hear=1)  # cut off during the introduction
        _, lines = self.say("And decide what should I study now.")
        self.assertEqual([l.speaker for l in lines], ["kai", "sage", "nova", "kai", "sage", "nova", "astrix"])
        self.assertEqual(debate.options(self.brain.debate.topic), ("English", "Math"))

    def test_calling_on_one_of_them(self):
        self.say("debate tea or coffee")
        for said, who in (("Nova, what do you say?", "nova"), ("What does Kai think?", "kai"), ("And what about Sage?", "sage")):
            _, lines = self.say(said)
            self.assertEqual([l.speaker for l in lines], [who], said)
        _, lines = self.say("Thanks, I will drink tea")
        self.assertIsNone(lines)

    def test_verdict_and_stop(self):
        self.say("debate tea or coffee", hear=3)
        _, lines = self.say("Okay, sum it up")
        self.assertEqual([l.speaker for l in lines], ["astrix"])
        self.say("debate rent or buy", hear=2)
        report, lines = self.say("Stop the debate")
        self.assertIsNone(lines)
        self.assertIsNone(self.brain.debate)

    def test_side_question_pauses(self):
        self.say("debate tea or coffee", hear=3)
        _, lines = self.say("What time is it?")
        self.assertIsNone(lines)
        _, lines = self.say("How are you?")
        self.assertIsNone(lines)
        _, lines = self.say("Continue the debate")
        self.assertEqual(lines[0].speaker, "nova")

    def test_debate_it_uses_the_previous_message(self):
        self.say("I'm thinking of moving to Goa next year")
        self.say("Debate it")
        self.assertEqual(self.brain.debate.topic, "I'm thinking of moving to Goa next year")

    def test_no_topic_and_sensitive_topics(self):
        report, lines = self.say("Let's debate")
        self.assertIsNone(lines)
        self.assertIn("Ask for the topic", self.messages[-2]["content"])
        report, lines = self.say("Debate whether I should kill myself")
        self.assertIsNone(lines)
        self.assertIn("CARE", self.messages[-2]["content"])


if __name__ == "__main__":
    unittest.main()
