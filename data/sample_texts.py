"""
Sample texts for testing the summarization system.
"""

SAMPLE_TEXTS = {
    "ai_overview": {
        "title": "Artificial Intelligence Overview",
        "text": """
Artificial intelligence (AI) is intelligence demonstrated by machines, as opposed to the natural 
intelligence displayed by animals including humans. AI research has been defined as the field of 
study of intelligent agents, which refers to any system that perceives its environment and takes 
actions that maximize its chance of achieving its goals.

The term "artificial intelligence" had previously been used to describe machines that mimic and 
display human cognitive skills associated with the human mind, such as learning and problem-solving. 
This definition has since been rejected by major AI researchers who now describe AI in terms of 
rationality and acting rationally, which does not limit how intelligence can be articulated.

AI applications include advanced web search engines such as Google Search, recommendation systems 
used by YouTube, Amazon, and Netflix, understanding human speech such as Siri and Alexa, 
self-driving cars such as Waymo, generative or creative tools such as ChatGPT and AI art, 
automated decision-making, and competing at the highest level in strategic games such as chess 
and Go.

Machine learning is a method of data analysis that automates analytical model building. It is 
based on the idea that systems can learn from data, identify patterns and make decisions with 
minimal human intervention. Deep learning is part of a broader family of machine learning methods 
based on artificial neural networks with representation learning.

As machines become increasingly capable, tasks considered to require intelligence are often removed 
from the definition of AI, a phenomenon known as the AI effect. For instance, optical character 
recognition is frequently excluded from things considered to be AI, having become a routine 
technology. Modern machine capabilities generally classified as AI include successfully understanding 
human speech, competing at the highest level in strategic game systems, and autonomous cars.
        """.strip(),
        "reference": (
            "AI is machine intelligence that enables systems to perceive environments and achieve goals. "
            "Applications include search engines, recommendation systems, speech recognition, and self-driving cars. "
            "Machine learning and deep learning are key subfields enabling AI capabilities."
        ),
    },

    "climate_change": {
        "title": "Climate Change",
        "text": """
Climate change refers to long-term shifts in temperatures and weather patterns. These shifts may 
be natural, such as through variations in the solar cycle. But since the 1800s, human activities 
have been the main driver of climate change, primarily due to burning fossil fuels like coal, oil, 
and gas. Burning fossil fuels generates greenhouse gas emissions that act like a blanket wrapped 
around the Earth, trapping the sun's heat and raising temperatures.

Examples of greenhouse gas emissions that are causing climate change include carbon dioxide and 
methane. These come from using gasoline for driving a car or coal for heating a building. Clearing 
land and forests can also release carbon dioxide. Landfills for garbage are a major source of 
methane emissions. Energy, industry, transport, buildings, agriculture and land use are among the 
main emitters.

Climate change can affect our health, ability to grow food, housing, safety and work. Some of us 
are already more vulnerable to climate impacts, such as people living in small island nations and 
other developing countries. Rising sea levels, extreme weather and drought threaten people's homes 
and livelihoods. Many people are being forced to leave their homes because of climate hazards.

Limiting global temperature rise to 1.5°C compared to pre-industrial levels would significantly 
reduce the impacts of climate change on people and ecosystems. By 2030, global greenhouse gas 
emissions need to be cut by 45 percent from their 2010 levels and reach net zero by 2050. This 
requires strong actions in all sectors of society: energy, industry, transport, food, agriculture 
and land use. Renewable energy sources such as solar and wind power play an important role in 
reducing greenhouse gas emissions.
        """.strip(),
        "reference": (
            "Climate change is driven by human fossil fuel burning that traps heat via greenhouse gases. "
            "It threatens health, food, housing and safety, especially in vulnerable regions. "
            "Cutting emissions 45% by 2030 and achieving net zero by 2050 is required to limit warming to 1.5°C."
        ),
    },

    "nlp_summarization": {
        "title": "Extractive Text Summarization",
        "text": """
In the age of information overload, the need for efficient text summarization techniques is 
paramount. Extractive text summarization, a subfield of natural language processing (NLP), aims to 
condense lengthy documents into concise summaries by selecting the most important sentences or phrases.

Extractive summarization works by identifying key sentences from the original text and combining 
them to form a summary. Unlike abstractive summarization, which generates new sentences, extractive 
methods preserve the original wording. This makes them more reliable for factual content since they 
cannot introduce incorrect information.

Several approaches exist for sentence scoring in extractive summarization. TF-IDF (Term Frequency-
Inverse Document Frequency) measures the importance of words in a sentence relative to the whole 
document. TextRank, inspired by Google's PageRank algorithm, builds a graph of sentences and uses 
link analysis to determine which sentences are most central. Neural approaches using transformers 
like BERT can capture semantic meaning beyond keyword matching.

Evaluation of summarization systems typically uses the ROUGE metric (Recall-Oriented Understudy 
for Gisting Evaluation). ROUGE measures the overlap of n-grams between machine-generated and 
human-written reference summaries. Common variants include ROUGE-1 (unigram overlap), ROUGE-2 
(bigram overlap), and ROUGE-L (longest common subsequence).

Applications of text summarization are widespread. News aggregators use it to show article previews. 
Legal and medical professionals use it to review long documents quickly. Customer service platforms 
use it to summarize chat histories. As the volume of digital text continues to grow, automatic 
summarization becomes increasingly valuable for information retrieval and knowledge management.
        """.strip(),
        "reference": (
            "Extractive text summarization selects key sentences from documents rather than generating new text. "
            "TF-IDF, TextRank, and transformer models are used for sentence scoring. "
            "ROUGE metrics evaluate summary quality by measuring n-gram overlap with reference summaries."
        ),
    },
}
