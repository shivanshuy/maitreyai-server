from langchain_community.llms import LlamaCpp
from langchain_core.callbacks import CallbackManager, StreamingStdOutCallbackHandler, StdOutCallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langchain_core.messages import trim_messages
import re

from maitreyai_server.api.models import MessageRequest

import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

## https://python.langchain.com/docs/tutorials/chatbot/
## https://python.langchain.com/docs/how_to/chatbots_memory/

# Define trimmer
# count each message as 1 "token" (token_counter=len) and keep only the last two messages
trimmer = trim_messages(strategy="last", max_tokens=4, token_counter=len)

# Callbacks support token-wise streaming
callback_manager = CallbackManager([StdOutCallbackHandler()])

llm = LlamaCpp(
    model_path="/root/maitreyai-server/llm/Mistral-7B-Instruct-v0.3.Q4_K_M.gguf",
    # model_path="C:/shiv/projects/ai-projects/maitreyai-server/llm/mistral-7b-instruct-v0.3-q8_0.gguf",
    temperature=1.0,
    max_tokens=32000,
    n_ctx=4096,
    top_p=1,
    callback_manager=callback_manager,
    verbose=True,
    #stop= ["[/INST]"]
    #messages_to_prompt=messages_to_prompt,
    #completion_to_prompt=completion_to_prompt,
    #stop=["Human"] # Necessary To give the model a hint to stop generating text after the prompt. Otherwise it's going in lengthy question answer mode.
    stop=["Human"]
)

logger.info(f'######################################  llm Initlialized ######################################## : {llm}')

# Define a new graph
workflow = StateGraph(state_schema=MessagesState)

system_prompt = (
        "You are a helpful assistant. "
        "Your response must be sharp, concise, and terse."
        "Don't genarate followup Human question and it's answer. Please answer only what is asked."
        "If answer is long then make it short in maximum 3 sentences"
    )

# Define the function that calls the model
def call_model(state: MessagesState):
    trimmed_messages = trimmer.invoke(state["messages"])
    messages = [SystemMessage(content=system_prompt)] + trimmed_messages
    response = llm.invoke(messages)
    
    actual_response = response

    if "Assistant:" in response or "AI:" in response or "System:" in response:
        if "Human:" in response:            
            if "Assistant:" in response:
                actual_response = re.search(r'Assistant:\.(.*?)Human:', response).group(1).strip()
            elif "AI:" in response:
                actual_response = re.search(r'AI:\.(.*?)Human:', response).group(1).strip()
            elif "System:" in response:
                actual_response = re.search(r'System:\.(.*?)Human:', response).group(1).strip()
        else:
            if "Assistant:" in response:
                actual_response = response.split("Assistant:")[1].strip()
            elif "AI:" in response:
                actual_response = response.split("AI:")[1].strip()
            elif "System:" in response:
                actual_response = response.split("System:")[1].strip()

    return {"messages": AIMessage(content=actual_response)}


# Define the (single) node in the graph
workflow.add_edge(START, "model")
workflow.add_node("model", call_model)

# Add memory
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

def llm_chat(init: bool, session_id: str, message_request: MessageRequest):
    config = {"configurable": {"thread_id": session_id}}
    ## if(init):
        ## input_messages = [SystemMessage(content=system_prompt),
                          ## HumanMessage(message_request.content)]
    ## else:
        ## input_messages = [HumanMessage(message_request.content)]
    input_messages = [HumanMessage(message_request.content)]
    #result = llm.invoke(chatMessage_request.message.content)
    output = app.invoke({"messages": input_messages}, config)
    return output["messages"][-1]
    #return result



