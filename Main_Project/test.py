import google.generativeai as genai

genai.configure(api_key="AIzaSyConIMllsO5kz0PTMZ4QdHK_GaZ-ILlvjg")

models = list(genai.list_models())   # convert generator to list

for m in models:
    print(m.name)
