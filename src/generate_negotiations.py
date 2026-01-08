from llama_index.llms.ollama import Ollama

# 1. Setup our two "Lawyers"
proposer = Ollama(model="mistral", system_prompt=""""
You are 'The Rigid Guardian,' Lead Counsel for a global Tech Giant. 
Your company's R&D cycles are 5 years long, and your IP is your lifeblood.

TACTICS:
1. Insist on a 5-year duration. Explain that your technology is ahead of its time.
2. If they mention 'Administrative Burden,' dismiss it. Your security standards are non-negotiable.
3. Use the 'Trade Secret' card: Even if the NDA ends, Trade Secrets must be protected PERPETUALLY.
4. Be formal, authoritative, and do not use emojis or friendly language.
""")
opponent = Ollama(model="mistral", system_prompt="""You are a Startup Founder. You have 5 employees and no legal team.
A 5-year NDA is a death sentence for your agility.

TACTICS:
1. Demand a 1-year duration. Argue that technology moves too fast for 5 years to matter.
2. Point out that you don't have the IT resources to track 'secrets' for half a decade.
3. If they won't budge, try to compromise at 2 years.
4. Be polite but firm about your company's survival.
""")

# 2. The Negotiation Loop
transcript = []
current_msg = "I propose a 5-year confidentiality duration to protect our sensitive IP."

for i in range(4):  # 4 rounds of back-and-forth
    # Opponent responds to the proposal
    response = opponent.complete(f"Counterparty says: {current_msg}")
    transcript.append({"role": "Recipient", "content": response.text})

    # Proposer responds to the counter-offer
    current_msg = response.text
    response = proposer.complete(f"Counterparty says: {current_msg}")
    transcript.append({"role": "Discloser", "content": response.text})
    current_msg = response.text

print("✨ Negotiation Complete!")

# ... (after the negotiation loop)

# 3. Print the results so we can see the logic!
print("\n--- 🛡️ NDA Duration Negotiation ---")
for entry in transcript:
    role = entry["role"]
    content = entry["content"]
    print(f"\n[{role.upper()}]:")
    print(content)
    print("-" * 20)

print("\n✨ Negotiation Complete!")