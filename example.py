import os
from pathlib import Path
from openai import OpenAI


def load_token(env_path: str | None = None) -> str:
    env_file = Path(env_path) if env_path else Path(__file__).resolve().parent / ".env"

    if env_file.exists():
        with env_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key == "HF_TOKEN":
                    os.environ.setdefault(key, value)
                    return value

    return os.environ.get("HF_TOKEN", "")


def create_client() -> OpenAI:
    token = load_token()
    if not token:
        raise RuntimeError("HF_TOKEN is missing. Add it to .env or set the environment variable.")

    return OpenAI(
        base_url="https://router.huggingface.co/v1",
        api_key=token,
    )


def ask_question(client: OpenAI, prompt: str) -> str:
    completion = client.chat.completions.create(
        model="moonshotai/Kimi-K2-Instruct-0905",
        messages=[
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
    )
    return completion.choices[0].message.content or ""


def main() -> None:
    try:
        client = create_client()
    except RuntimeError as exc:
        print(exc)
        return

    print("GenAI Chat App")
    print("Type 'exit' or 'quit' to leave the chat.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break

        if not user_input:
            print("Please enter a question.\n")
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        try:
            answer = ask_question(client, user_input)
            print(f"Assistant: {answer}\n")
        except Exception as exc:
            print(f"Error: {exc}\n")


if __name__ == "__main__":
    main()