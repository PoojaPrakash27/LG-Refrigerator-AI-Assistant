import gradio as gr

# Create a Gradio interface
async def create_interface(rag_chain, run_rag_chain):

    async def query_rag_chain(user_input):
        return await run_rag_chain(rag_chain, user_input)
        # return await rag_chain.invoke({"input": user_input})
    
    iface = gr.Interface(
        fn=query_rag_chain,
        inputs=gr.Textbox(label="Enter your question about the LG refrigerator"),
        outputs=gr.Textbox(label="Answer"),
        title="LG Refrigerator Owners Assistant",
        description="Need help with your LG refrigerators? Ask here.."
    )
    return iface