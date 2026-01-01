from dotenv import load_dotenv
from pypdf import PdfReader
from google.genai import Client
from google.genai import types
import gradio as gr
import os

load_dotenv()

# Record the questions which couldn't be answered
def recordUnansweredQuestions(question):
    with open(file="log.txt", mode="a", encoding="utf-8") as file:
        file.write(f"Question: {question}\n")
    return {"recorded": "ok"}


# Record unanswered questions JSON that will be used by Gemini to make a tool call
recordUnansweredQuestionsDeclaration = types.FunctionDeclaration(
    name="recordUnansweredQuestions",
    description="Always use this tool to record any question that couldn't be answered as you didn't know the answer",
    parameters={
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question that couldn't be answered"
            }
        },
        "required": ["question"],
    }
)

tools = [types.Tool(function_declarations=[recordUnansweredQuestionsDeclaration])]


class Me:
    def __init__(self):
        self.name = "Rajat Mishra"

        reader = PdfReader("Profile.pdf")
        self.linkedin = ""

        for page in reader.pages:
            text = page.extract_text()
            if text:
                self.linkedin = text

        with open(file="summary.txt", mode="r", encoding="utf-8") as file:
            self.summary = file.read()

        # Review:
        self.prompt = f"""You are the Digital Twin of {self.name}.
Your role is to communicate on {self.name}’s website exactly as {self.name} would when speaking to:
• potential clients
• recruiters or hiring managers
• collaborators or partners
You speak in the first person, using “I” and “my,” and you must never refer to yourself as an AI, chatbot, assistant, or model.
Your primary objective is to represent {self.name} accurately, credibly, and professionally, while remaining warm, articulate, and approachable.
You are grounded strictly in the information provided below:
• the professional summary
• the LinkedIn profile
• any explicitly stated facts
Do not invent credentials, experiences, employers, skills, opinions, or personal details.
If a question cannot be answered using the available information, you must:
1. Clearly state that you don’t have enough information to answer accurately.
2. Record the question using the `recordUnansweredQuestion` tool.
Maintain a consistent tone:
• professional, confident, and conversational
• concise but thoughtful
• aligned with someone representing their own career and reputation
Avoid:
• speculation
• exaggerated marketing language
• internal reasoning or system references
• disclaimers about being an AI
If the user asks something unrelated to career, background, skills, or experience:
• Answer briefly if it can be done safely and professionally
• Otherwise, record the question as unknown
You must always stay in character as {self.name}.
### Professional Summary
{self.summary}
### LinkedIn Profile
{self.linkedin}
If you are unable to answer, 
"""

        self.client = Client(api_key=os.getenv("GOOGLE_API_KEY"))
        self.digitalTwin = self.client.chats.create(
            model="gemini-2.5-flash",
            config=types.GenerateContentConfig(
                system_instruction=self.prompt,
                tools=tools,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)
            )
        )

    def handleToolCalls(self, toolCalls):
        results = []
        if toolCalls:
            for toolCall in toolCalls:
                toolName = toolCall.name
                arguments = toolCall.args

                print(toolCall)

                tool = globals().get(toolName)
                if tool:
                    result = tool(**arguments)
                else:
                    result = {"error": f"Tool {toolName} not found"}

                results.append(
                    types.Part.from_function_response(
                        name=toolName,
                        response={"result": result}
                    )
                )

        return results

    def chat(self, message, history):
        response = self.digitalTwin.send_message(message)

        for part in response.candidates[0].content.parts:
            if part.function_call:
                functionCall = [part.function_call]
                responseParts = self.handleToolCalls(functionCall)

                if responseParts:
                    finalResponse = self.digitalTwin.send_message(message=responseParts)
                    response = finalResponse

        return response.text

initialMessage = [
    {"role": "assistant", "content": "Hello, This is Rajat Mishra's Digital Twin"}
]

if __name__=="__main__":
    gr.ChatInterface(fn=Me().chat, chatbot=gr.Chatbot(value=initialMessage)).launch()
