# Astrix

Four personal voice assistants you talk to in the browser, in English or Hindi. They remember
you, learn how you talk, and run on free, open-source models on your own laptop. No paid API
and no API key.

- [Who you can talk to](#who-you-can-talk-to)
- [Set up and run](#set-up-and-run)
- [Talking to them](#talking-to-them)
- [Memory, and learning how you talk](#memory-and-learning-how-you-talk)
- [Everyday tools](#everyday-tools)
- [What each persona is best at](#what-each-persona-is-best-at)
- [The unusual features](#the-unusual-features)
- [The page](#the-page)
- [Tray app and phone](#tray-app-and-phone)
- [Your data and privacy](#your-data-and-privacy)
- [Known limits](#known-limits)
- [For developers](#for-developers)

## Who you can talk to

| | Role | Voice | Best at |
|---|---|---|---|
| **Astrix** | Everyday | Indian female (`hf_alpha`) | Quick answers, weather, reminders, daily life |
| **Sage** | Researcher | British male (`bm_george`) | Reading full web pages, comparing things, your documents |
| **Kai** | Coach | American male (`am_michael`) | Focus sessions, workouts, habits, goals |
| **Nova** | Storyteller | British female (`bf_emma`) | Stories, quizzes, riddles, the ongoing night story |

- **Separate:** each persona's memory of you and its past chats.
- **Shared:** reminders, notes, lists, habits and goals.
- All four use the same local language model, so switching is instant.

Names, voices and speaking speeds can be changed in Settings on the page.

## Set up and run

You need Windows, Python 3.11 and an NVIDIA GPU with about 6 GB of memory.

1. Install [Ollama](https://ollama.com) and pull the model:
   ```
   ollama pull qwen3:4b-instruct
   ```
2. Create the environment and install:
   ```
   python -m venv venv-voice
   venv-voice\Scripts\python.exe -m pip uninstall -y onnxruntime
   venv-voice\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Optional: copy `.env.astrix.example` to `.env.astrix` and change what you like.
4. Start it:
   ```
   venv-voice\Scripts\python.exe -m astrix.server
   ```
5. Open http://127.0.0.1:8001, pick someone, click **Talk** and allow the microphone.

The first start downloads the speech models (about 2 GB). To stop, press `Ctrl+C` and give it a
few seconds: it saves what it learned from your last chat and frees the GPU.

Two settings worth filling in:

- `ASTRIX_HOME_CITY`, so "what's the weather?" works without naming a city.
- `ASTRIX_CONTACT`, your email. Wikipedia refuses automated requests without a contact, and Sage's
  answers are much better with Wikipedia. It is sent to Wikipedia only.

## Talking to them

- **By voice:** just talk. You can interrupt at any time and they stop to listen.
- **By typing:** use the box under the conversation, during a call or without one.
- **Three mic modes:**
  - *Always listening* is the normal call.
  - *Hold Space to talk* is for noisy rooms.
  - *Hands-free* sleeps until it hears "Hey Astrix" (or Sage, Kai, Nova), then listens until about
    40 seconds pass without you speaking.
- **Hindi:** they detect English or Hindi by themselves. Hindi replies are written in Devanagari and
  spoken with Hindi pronunciation. Hinglish works too.

## Memory, and learning how you talk

**What they remember.** After each chat they save a short summary and any new facts you told them.

- "Remember that my sister's birthday is on 4 March."
- "What did I tell you about my sister?" / "Forget about my sister."
- On the page you can edit or delete single memories, search past chats, or forget everything.

**How they adapt to you:**

- **You tell them, and it sticks:** "keep it short", "give me more detail", "talk to me in
  Hinglish", "no jokes", "call me Sam", "stop saying great question".
- **They notice patterns** after a few chats: how long your sentences are, how much Hindi you mix in,
  when you talk and what you keep asking about. If you check the weather every morning, they start
  offering it.
- **They reflect after each chat**, with notes such as "gets straight to the point".

You can see all of this under "How I talk with you" on the page.

## Everyday tools

Every persona can do these.

| Tool | Say something like |
|---|---|
| Timers | "Set a pasta timer for 8 minutes" |
| Reminders | "Remind me at 6 pm to call Mom", "Remind me tomorrow at 9 to pay rent" |
| Repeating reminders | "Remind me every Monday at 10 am to send the report", "…on weekdays at 7 to stretch", "…every 2 hours to drink water" |
| Managing them | "What reminders do I have?", "Cancel the pasta timer" |
| Lists | "Add milk and eggs to my shopping list", "Cross eggs off my shopping list", "What's on my to-do list?" |
| Notes | "Note that the bike service is due in March" |
| Weather | "Will it rain in Pune tomorrow?" |
| Web search | "Who won the IPL final?" |
| News | "What's the news today?", "Any cricket news?" |
| Daily briefing | "Brief me", or "Good morning" before noon: weather, reminders, lists, headlines |
| Time and dates | "What time is it in London?", "How many days until Christmas?" |
| Maths and units | "18% of 2,450", "What's 3 lakh times 12?", "5 miles in km" |
| Currency | "Convert 100 dollars to rupees" (live rates) |
| Translation | "How do you say thank you in Japanese?" |
| Links | Paste a link: "summarise https://…" |
| Your documents | Add PDFs or text files on the page, then "what do my documents say about…" |
| Save an answer | "Save that" puts the last answer in your notes |

- **Reminders** are spoken aloud during a call. Otherwise the page beeps, shows a banner and reads
  them out. Any that came due while Astrix was off show up as missed.
- **Times, dates, maths, units and scores** are worked out by code, not by the language model, so
  they are exact.
- **Translations** are spoken in a native voice for French, Spanish, Italian, Portuguese, Japanese,
  Chinese and Hindi. Other languages get a pronunciation guide instead.

## What each persona is best at

### Sage, the researcher

- Opens and reads the top pages instead of only the search snippets, and shows clickable sources.
- Compares things: "Compare the Pixel and the iPhone" researches both sides, then says which suits whom.

### Kai, the coach

- **Focus sessions:** "Start a focus session" runs 25 minutes, then a 5 minute break.
- **Workouts:** "Four rounds of 40 seconds on, 20 seconds off" calls out every round.
- **Habits:** "I did my workout" logs it. "What's my workout streak?" checks it.
- **Goals:** "My goal is to run 5 km by March", "How am I doing on my goals?"
- **Check-ins and reviews:** "Check in with me every evening", "Weekly review".

### Nova, the storyteller

- **Quizzes:** "Quiz me on cricket" asks five questions and keeps score. Most topics use a built-in
  bank of checked questions, so a right answer is not marked wrong.
- **Riddles and one-off stories:** "Give me a riddle", "Tell me a story about a dragon".
- **The ongoing night story:** see below.

## The unusual features

These are things a voice assistant does not normally do. All work by voice or typing, and with any
persona unless noted.

### Persona debate

The personas argue your question out in their own voices. Kai is for it, Sage is against it, Nova
finds a third angle, and Astrix sums up and asks which side you are on.

- **Start:** "Debate whether I should quit my job", "Let's debate tea or coffee", or tell them
  something and say "Debate it".
- **Join in:** interrupt with "I think Sage is right, because…". Sage builds on your point, Kai tries
  to win you back, and Astrix sums up again.
- **Control:** "go on", "sum it up", "stop the debate", "another round". If you ask for the time in
  the middle, the debate waits until you say "continue the debate".

Topics that sound like self-harm are never debated. They get a caring reply instead.

### They speak first

Mention something coming up ("I have an interview on Friday at 3", "kal mera exam hai") and the
persona you told asks you afterwards how it went, about two hours after the event.

- They ask aloud in a call or on the open page, with Talk, Type and Not now buttons. If Astrix was
  off, they ask the next time you are there.
- They only speak up between 9 am and 9 pm, one question at a time.
- "Ask me tomorrow at 6 how my presentation went." / "Don't ask me about the interview."
- **Will ask you about** on the page lists what is planned. "Don't ask" removes one.
- Everyday things (lunch, the gym, shopping) and other people's events are ignored.
- Events are noted when a chat ends. A typed chat counts as ended after 15 quiet minutes.

Turn it off with `ASTRIX_FOLLOWUPS=false`.

### Call your past self

Your old chats become something you can ask about, or talk to.

- **Ask:** "What was I worried about last month?", "What did we talk about on Monday?", "When did I
  first mention the guitar?" The answer uses your own words, with dates.
- **See how you changed:** "How has my thinking about my job changed?" compares what you said first
  with what you said later.
- **Call:** "Call my past self from September" (or "from three weeks ago"). You talk to who you were
  then, over an old telephone line. They only know what you had said by that time, so they have no
  idea what came next. "Hang up" brings you back.

Each persona only knows the chats you had with that persona.

### Devil's advocate

They stop agreeing with you and go after your plan.

- **Start:** "Play devil's advocate on my plan to quit my job", "Poke holes in my plan to…", "Talk me
  out of buying a PS5".
- They may use your own past against you: "You said you bought a guitar and only played it twice."
- Each time you defend the plan they press a different weak spot: hidden cost, staying power, testing
  it small first, what could go wrong, and your real reason.
- "So should I do it?" gets an honest verdict. "Okay, stop" ends it.

For plans that are good for you, like quitting smoking or seeing a doctor, they only question *how*,
never *whether*. If you say it hurt, they stop and apologise.

### Rehearsal mode

Practise a hard conversation, then hear how you did.

- **Interview:** "Do a mock interview for a data analyst job"
- **Angry client:** "Pretend to be an angry client, the website is two weeks late"
- **Your boss:** "Act as my boss, I want to ask for a raise"
- **Investor:** "I want to practice my startup pitch"
- **Anyone else:** "Pretend you're my landlord"

The other side has its own voice, stays in character and pushes back for about five exchanges. Say
"How did I do?" any time for feedback:

- **Delivery**, measured from your microphone by code: words a minute, filler words, long silences,
  rambling, and answers that were too short.
- **Content:** your best moment, your weakest answer, a better way to say it, and what to prepare.

"Let's do that again" repeats the scene and compares your filler words with last time. While a
rehearsal runs, everything you say counts as an answer, so end it before asking for a timer.
Typed rehearsals have no pace or pauses to measure.

### Nova's night story

One ongoing story with you as the hero, told by Nova. "Tell me a bedtime story" starts it and
"Continue our story" carries on.

1. Nova asks for one thing from your day. Say "just start" to skip.
2. She tells a chapter in three parts, where somebody in the story goes through what you did.
3. It ends on a choice. Your answer is saved, and the next chapter begins from there.

- "Make it funnier" while she is talking steers the story. "Good night" stops and saves it.
- "What happened in our story?" recaps. "Start a new story about pirates on the moon" begins another.
- **Our story** on Nova's page lets you read every chapter again.

### Your weekly podcast

"Play my weekly podcast": Kai and Nova host a funny show of a few minutes about your week. It covers
what you told them, your habits and goals, what you avoided, and what is coming up.

- Talk back and a host answers you on air, then the show goes on.
- "Skip", "stop the show", "play the show again".
- On Sunday evening Nova offers it herself, if the week gave her enough to talk about.
- Every quote and number is checked by code against what you really said and did. The jokes around
  them are made up.

This is the only feature that looks at your chats with **all four** personas. It never uses your saved
notes, because those can hold things like passwords.

## The page

- **Persona cards** to switch, each with a "Hear voice" button.
- **Live conversation** with speaker names, sources, and small notes when they search or save something.
- **Side panels** for reminders, planned questions, notes and lists, documents, habits and goals
  (Kai), the night story (Nova), and what they remember about you.
- **Settings (⚙):** names, voices with preview, speaking speed, and your home city.
- **Past chats:** browse and search every conversation.
- **Backup:** export to one file, and import it again.

## Tray app and phone

**Tray app.** Double-click `Start Astrix.bat`. An icon appears near the clock with Open Astrix,
Restart, Open logs, Start with Windows and Quit. Quit frees the GPU.

**Phone on the same Wi-Fi:**

1. In `.env.astrix` set `ASTRIX_LAN=true` and `ASTRIX_ACCESS_CODE=` to at least 6 characters.
2. Restart Astrix. If Windows Firewall asks, allow Python on private networks.
3. On the phone, open the `https://<laptop-ip>:8443` address from the log and enter the code. The
   phone warns once about the certificate, because Astrix made it itself.

## Your data and privacy

Speech recognition, the language model and the voices all run on your laptop. Astrix goes online only
for these, and only when you ask for something that needs it:

| For | Goes to |
|---|---|
| Web search | Search engines (through `ddgs`) and Wikipedia |
| Sage's research, pasted links | The pages themselves |
| Weather | Open-Meteo |
| News | Google News, with Bing News, Times of India, The Hindu and BBC as fallbacks |
| Currency | frankfurter.app and open.er-api.com |

Everything personal is in the `data/` folder, which git ignores:

| File | What is in it |
|---|---|
| `memory.json`, `memory-<persona>.json` | Facts, chat summaries and learned style |
| `history/` | Past chats |
| `reminders.json`, `notes.json`, `habits.json` | Reminders, lists and notes, habits and goals |
| `followups.json` | What they plan to ask you about |
| `rehearsals.json` | Rehearsal scores (numbers only) |
| `saga.json` | Nova's night story |
| `podcast.json` | Recent weekly shows |
| `documents/`, `settings.json` | Files you added, and your settings |

- **Backup** covers memories, chats, reminders, notes, habits, planned questions, the story, shows and
  scores. It does not include your documents or settings, so copy those yourself.
- **Forget everything** clears one persona's memory, past chats and planned questions, plus all saved
  weekly shows. On Nova it also deletes the night story. Notes, reminders and habits stay.
- What anyone says while playing a part (debaters, devil's advocate, rehearsals, the story, the show)
  is kept out of their memory of you.

## Known limits

- **The model is small (4B).** It sometimes gets facts wrong or makes up a detail, above all for vague
  questions. Treat debates, devil's advocate and "better answers" as ideas, not facts.
- **Hindi is basic.** Conversations work, but long Hindi replies can ramble. Hindi debates are kept to
  one round for that reason.
- **They must be running** to remind you or ask you something, with the page open or a call going.
- **The past self, devil's advocate and the weekly show get better with time.** They need real chats
  to draw on.
- **Not yet tried in real use:** a real phone on Wi-Fi, the tray menu, "Start with Windows", and the
  Sunday show offer on an actual Sunday.

## For developers

```
venv-voice\Scripts\python.exe -m unittest discover -s tests -t .
venv-voice\Scripts\python.exe scripts\check_brain.py
```

The second chats with the assistant in text, without a microphone, using a throwaway memory file.
How a turn flows and what to watch out for is in [CLAUDE.md](CLAUDE.md).

**Built with:** Pipecat (real-time voice), faster-whisper large-v3-turbo (listening), Qwen3 4B Instruct
through Ollama (thinking), Kokoro-82M (speaking), FastAPI (server), and one plain HTML page.

| Path in `astrix/` | What it is |
|---|---|
| **Core** | |
| `server.py` | Web server: the page, calls, typed chat, and the API for every panel |
| `pipeline.py` | Real-time voice pipeline: microphone to speech |
| `brain.py` | What happens on each turn, and what is learned after a chat |
| `personas.py`, `prompts.py` | The four personas, the system prompt and speech clean-up |
| `turns.py` | Conversation helpers, including which voice speaks a line |
| `llm.py`, `models.py` | Calls to Ollama, and keeping models loaded |
| `config.py`, `user_settings.py` | Settings from `.env.astrix` and from the page |
| **Memory** | |
| `memory.py`, `history.py`, `style.py` | Facts and summaries, past chats, how you talk |
| **Everyday tools** | |
| `router.py`, `web_search.py`, `reader.py` | When to look something up, searching, reading pages |
| `weather.py`, `news.py`, `currency.py`, `calc.py` | Live weather, headlines, rates, exact maths and time |
| `reminders.py`, `notes.py`, `documents.py` | Timers and reminders, lists and notes, your files |
| `bilingual.py`, `wake.py` | Hindi and translation, the hands-free wake word |
| **Personas' specialities** | |
| `coach.py` | Kai: focus, workouts, habits, goals |
| `games.py`, `quiz_bank.py` | Nova: quizzes and riddles |
| **Unusual features** | |
| `debate.py` | Persona debate |
| `followups.py` | Speaking first |
| `past.py` | Questions about old chats, and the call |
| `devil.py` | Devil's advocate |
| `rehearsal.py` | Rehearsal mode |
| `saga.py` | Nova's night story |
| `podcast.py` | The weekly show |
| **Running it** | |
| `lan.py`, `tray.py` | Phone access, and the tray icon |

The page itself is `web/index.html`.
