<div align="center">

<table>
<tr>
<td width="170" align="center"><img src="assets/mascot.svg" width="140" alt="Two cartoon robots passing a note: a headset-wearing proxy and a purple code-interpreter assistant."></td>
<td>
<h1>Data Analysis Agent 2</h1>
<b>A two-agent data analyst: an AutoGen proxy sends tasks</b><br>
<b>to an OpenAI code-interpreter assistant.</b>
</td>
</tr>
</table>

<p align="center">
<a href="#quickstart"><img src="https://img.shields.io/badge/QUICK_START-RUN_IT-22C55E?style=for-the-badge&labelColor=0D1117" alt="QUICK START: RUN IT"></a>
<img src="https://img.shields.io/badge/PYTHON-3.11-3776AB?style=for-the-badge&labelColor=0D1117" alt="PYTHON: 3.11">
<img src="https://img.shields.io/badge/AGENTS-AUTOGEN_0.2-0078D4?style=for-the-badge&labelColor=0D1117" alt="AGENTS: AUTOGEN 0.2">
<img src="https://img.shields.io/badge/STATUS-LEGACY_API-F59E0B?style=for-the-badge&labelColor=0D1117" alt="STATUS: LEGACY API">
<img src="https://img.shields.io/badge/STACK-OPENAI_ASSISTANTS-412991?style=for-the-badge&labelColor=0D1117" alt="STACK: OPENAI ASSISTANTS">
</p>
<p align="center">
<img src="https://img.shields.io/badge/AutoGen-0078D4?style=flat" alt="AutoGen">
<img src="https://img.shields.io/badge/OpenAI-412991?style=flat&logo=openai&logoColor=white" alt="OpenAI">
<img src="https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white" alt="pandas">
<img src="https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white" alt="Jupyter">
<img src="https://img.shields.io/badge/python--dotenv-475569?style=flat" alt="python-dotenv">
</p>
<!-- LIVE_DEMO -->

<img src="https://readme-typing-svg.demolab.com/?font=Fira+Code&color=22C55E&background=0D1117&width=600&center=true&vCenter=true&lines=jupyter+lab+agent.ipynb" alt="Animated terminal line typing: jupyter lab agent.ipynb">

<img src="assets/story.svg" width="100%" alt="Comic strip: two robot agents are needed for chat plus code execution, an AutoGen proxy and OpenAI code-interpreter assistant are wired together, and the project is now legacy because the Assistants API was sunset on 26 August 2026.">

[Features](#features) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Results](#results) · [Roadmap](#roadmap)

<img src="assets/banner.svg" alt="Data Analysis Agent 2: an AutoGen UserProxyAgent sends a task to a GPTAssistantAgent with the OpenAI code interpreter, which returns results and charts." width="900">

</div>

## 📰 News

- **2026-12-03**: Illustrated README: mascot, comic strip and badge grid.
- **2026-12-03**: README polish, logo and notebook fixes (PR #1).
- **2024-09-14**: Repository created; notebook uploaded.


> **Status: legacy.** The notebook is built on the OpenAI Assistants API, which OpenAI sunset on 26 August 2026 (see the [Assistants docs](https://developers.openai.com/api/docs/assistants)), and on model `gpt-4-1106-preview`. It cannot run against the live API as written. Porting to the Responses API is the first roadmap item.

## Features

- Uploads a CSV to OpenAI file storage and attaches it to a code-interpreter assistant
- `GPTAssistantAgent` (AutoGen) wraps the assistant; a `UserProxyAgent` sends the task prompt
- Example task prompt covers top products, order counts, average revenue per category, filtering and plots
- Deletes the assistant at the end to clean up

## Architecture

```mermaid
flowchart LR
  U[UserProxyAgent] -- task prompt --> G[GPTAssistantAgent]
  G --> A[OpenAI assistant + code interpreter]
  F[CSV in OpenAI file storage] --> A
  A -- results / charts --> U
```

## Tech stack

Python 3.11, `pyautogen` 0.2.x, `openai`, `python-dotenv`, pandas, Jupyter.

## Quickstart

```bash
git clone https://github.com/RijulBhardwaj/Data_Analysis_Agent_2.git
cd Data_Analysis_Agent_2
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env     # add OPENAI_API_KEY, optionally DATA_PATH
jupyter lab agent.ipynb
```

Dataset: the notebook expects Kaggle's "Amazon Sale Report" CSV (`Amazon_Sale_Report.csv`), which is not in the repo. The notebook cells were reordered and the hard-coded Windows path and a `llm_config` typo fixed, but the code has not been re-run against the API.

## Results

The committed notebook has no saved outputs, so no results are claimed.

## Roadmap

- Port from the Assistants API to the Responses API (code interpreter tool) and a current model
- Add a small sample CSV and saved outputs
- Optional Streamlit front end

---

## Design flow (original notes)

### 1. **Setup and Initialization**

1. **Environment Setup**:
   - Install necessary libraries (`pi-autogen`, `python-dotenv`, etc.).
   - Set up environment variables, including your OpenAI API key.

2. **File Upload**:
   - Upload the CSV file to OpenAI’s file storage to make it accessible for processing.

### 2. **Assistant Creation**

1. **Create Assistant**:
   - Use OpenAI's API to create an assistant configured with the necessary instructions and model. This assistant is set up to handle Python code and interact with the data.

2. **Integration with Autogen**:
   - Define a `GPTAssistantAgent` in Autogen. This agent will use the previously created OpenAI assistant and handle communication and task execution.

### 3. **Task Definition**

1. **Define Task**:
   - Create a structured prompt detailing the required analyses. This prompt is formulated to cover various data operations and analysis tasks.

2. **Task Submission**:
   - The prompt is sent to the `UserProxyAgent` to initiate communication with the GPT assistant. This agent acts as the user interface for interacting with the assistant.

### 4. **Processing Flow**

#### A. **Prompt Submission and Task Execution**

1. **Prompt Transmission**:
   - The `UserProxyAgent` sends the defined task prompt to the `GPTAssistantAgent`.

2. **Task Parsing**:
   - The `GPTAssistantAgent` parses the task prompt and translates it into actionable steps. This includes breaking down complex tasks into smaller, manageable pieces of code or instructions.

#### B. **Code Interpretation**

1. **Code Execution Environment**:
   - The assistant operates in a code execution environment (a sandbox) designed to securely execute Python code. This environment is isolated to prevent unauthorized access or changes to the system.

2. **Data Interaction**:
   - The assistant uses the code interpreter to interact with the uploaded CSV file, perform calculations, and generate results. The environment supports common Python libraries and functions required for data analysis.

3. **Execution and Results**:
   - The assistant executes the code based on the parsed instructions. It performs operations such as sorting, filtering, aggregation, and plotting, then compiles the results.

#### C. **Result Handling and Output**

1. **Results Compilation**:
   - Once the code is executed, the results are compiled and formatted. This includes summaries, visualizations, and other output data.

2. **Response Delivery**:
   - The results are sent back to the `UserProxyAgent`, which then presents them to the user. The final output might include text summaries, charts, or tables.

### 5. **Clean-Up**

1. **Resource Management**:
   - After the tasks are completed, the assistant is deleted to free up resources. This ensures that temporary data and configurations are properly cleaned up.

2. **Session Termination**:
   - The interaction session ends, and any remaining temporary files or settings are removed.

### Detailed Example

Here’s a more specific example to illustrate the process:

1. **Task Definition**:
   - Task prompt: “Filter all rows where ‘Region’ is ‘Europe’ and calculate the average revenue per product.”

2. **Prompt Handling**:
   - The `GPTAssistantAgent` parses this request and determines the necessary code:
     ```python
     europe_sales = df[df['Region'] == 'Europe']
     avg_revenue_per_product = europe_sales.groupby('Product')['Revenue'].mean()
     ```

3. **Execution in Sandbox**:
   - The code is executed in the sandbox environment. The assistant reads from the CSV file, filters the data, performs the aggregation, and generates the average revenue per product.

4. **Results**:
   - The results are formatted and sent back. For example:
     ```text
     Average revenue per product in Europe:
     Product A: $5000
     Product B: $3000
     ```

5. **Output Delivery**:
   - The results are returned to the `UserProxyAgent` and presented to the user.

This design flow ensures that tasks are processed securely and efficiently, leveraging both Autogen’s framework and OpenAI’s powerful language models for data analysis and interpretation.
