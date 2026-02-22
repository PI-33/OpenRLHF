from torch.utils.data import Dataset
from tqdm import tqdm


def _build_example_intro(example_input_list, example_output_list):
    """根据 example_input / example_output 列表构造 example_intro 段落（CURE 风格）"""
    n_example = len(example_input_list)
    example_input_str = ", ".join([repr(item) for item in example_input_list])
    example_output_str = ", ".join([repr(item) for item in example_output_list])

    if n_example == 0:
        return " "
    elif n_example == 1:
        return (
            f"We already have one test sample:\n"
            f" Its input is {example_input_str}. Its output is {example_output_str}.\n"
        )
    else:
        return (
            f"We already have {n_example} test samples:\n"
            f" The inputs are, respectively, {example_input_str}. "
            f"The corresponding outputs are {example_output_str}.\n"
        )


def preprocess_data(data, input_template=None, input_key="input", label_key=None, apply_chat_template=None) -> str:
    if apply_chat_template:
        problem = data.get("question", "")
        special_requirements = "You should use input() to input and print() to output in your script."

        # ======== 1. 构造 code_prompt（代码生成） ========
        code_chat = [
            {"role": "system", "content": "You are a helpful assistant that helps users solve programming problems."},
            {"role": "user", "content": (
                f"You need to think first then write python script. {special_requirements}\n"
                f"This is the problem:\n{problem}"
            )},
        ]
        prompt = apply_chat_template(code_chat, tokenize=False, add_generation_prompt=True)

        # ======== 2. 构造 case_prompt（测试用例生成） ========
        example_input_list = data.get("example_input", [])
        example_output_list = data.get("example_output", [])
        example_intro = _build_example_intro(example_input_list, example_output_list)

        case_user_content = (
            "Given a coding task, instead of providing the final script, "
            "your task is to generate a new test example (both input, output and explanation).\n"
            f"This is the problem:\n{problem}\n\n"
            f"{example_intro}"
            "You need to provide a new test example. A good test example should be completely accurate "
            "and conform to the problem's format requirements, while also possessing enough discriminative "
            "power to distinguish correct code from incorrect code.\n"
            "Before providing a test example, you must think carefully and reason step by step to derive "
            "an input and output you are very confident are correct. For example, start by designing an "
            "input you can reliably handle, then compute the output step by step. If you're unsure about "
            "the output, revise or re-design the input to ensure accuracy. Directly providing input/output "
            "pairs without this process is discouraged, as it often results in low accuracy.\n"
            "Finally, after completing these previous thinking and derivation steps (you should not write "
            "the final test example unless you have gone through these steps very thoroughly), you MUST "
            "put your final test example in the following format:\n\n"
            "**Test Input:**\n```input here```\n\n"
            "**Test Output:**\n```output here```\n\n"
            "**Explanation:**\n\nexplanation here.\n"
        )
        case_chat = [
            {"role": "system", "content": "You are a helpful assistant help user generate test examples for coding tasks."},
            {"role": "user", "content": case_user_content},
        ]
        label = apply_chat_template(case_chat, tokenize=False, add_generation_prompt=True)

    else:
        prompt = data[input_key]
        if input_template:
            prompt = input_template.format(prompt)
        label = "" if label_key is None else data[label_key]
    return prompt, label


class PromptDataset(Dataset):
    """
    Dataset for PPO model

    Args:
        dataset: dataset for PPO model
        tokenizer: tokenizer for PPO model
        max_length: max length of input
    """

    def __init__(
        self,
        dataset,
        tokenizer,
        strategy,
        input_template=None,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.tokenizer = tokenizer

        # chat_template
        self.input_template = input_template
        input_key = getattr(self.strategy.args, "input_key", None)
        label_key = getattr(self.strategy.args, "label_key", None)
        apply_chat_template = getattr(self.strategy.args, "apply_chat_template", False)

        if apply_chat_template:
            apply_chat_template = self.tokenizer.apply_chat_template

        self.prompts = []
        self.labels = []
        self.datasources = []
        for data in tqdm(dataset, desc="Preprocessing data", disable=not self.strategy.is_rank_0()):
            prompt, label = preprocess_data(data, input_template, input_key, label_key, apply_chat_template)
            self.prompts.append(prompt)
            self.labels.append(label)
            self.datasources.append(data.get("datasource", "default"))

    def __len__(self):
        length = len(self.prompts)
        return length

    def __getitem__(self, idx):
        return self.datasources[idx], self.prompts[idx], self.labels[idx]

    def collate_fn(self, item_list):
        datasources = []
        prompts = []
        labels = []
        for datasource, prompt, label in item_list:
            datasources.append(datasource)
            prompts.append(prompt)
            labels.append(label)

        return datasources, prompts, labels
