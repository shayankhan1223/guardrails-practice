import asyncio
import os
from dotenv import load_dotenv
from pydantic import BaseModel
from openai.types.responses import ResponseTextDeltaEvent
from agents import (Agent,
                    Runner, 
                    AsyncOpenAI,
                    OpenAIChatCompletionsModel,
                    RunContextWrapper,
                    InputGuardrailTripwireTriggered,
                    GuardrailFunctionOutput,
                    TResponseInputItem,
                    input_guardrail
                    )
load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")

class MathInputChecker(BaseModel):
    is_math_input : bool
    reasoning : str

external_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

input_guardrail_agent = Agent(
    name="Input Guardrail",
    instructions="You are a strict classifier. "
        "If the input is a math-related question (involving numbers, equations, calculations, geometry, algebra, etc.), "
        "respond with is_math_input=True. "
        "If the input is NOT math (like geography, history, general knowledge), respond with is_math_input=False. "
        "Always explain your reasoning.",
    model= OpenAIChatCompletionsModel(model="gemini-2.5-flash", openai_client= external_client),
    output_type=MathInputChecker
)   

@input_guardrail
async def math_guardrail(ctx: RunContextWrapper, agent: Agent, input: str | list[TResponseInputItem])->GuardrailFunctionOutput:
    result = await Runner.run(input_guardrail_agent, input, context=ctx.context)

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered= not result.final_output.is_math_input
    )

math_tutor = Agent(
    name = "Math Tutor",
    instructions="You are a math tutor, explanation style beginner friendly",
    model="gpt-3.5-turbo",
    input_guardrails=[math_guardrail]
)

async def main():
    try:
        result = Runner.run_streamed(math_tutor, input="What was the most hard math problem?")  
        async for event in result.stream_events():
            if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
                print(event.data.delta, end="", flush=True)
    except InputGuardrailTripwireTriggered as e:
        print("\n❌ Guardrail triggered! Invalid input.")
        print("Details:", e)

if __name__ == "__main__":
    asyncio.run(main())