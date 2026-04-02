def parse_folder_name(folder_name: str):
    """
    Parse:
    1. 695,阿罗拉 拉达,075_151,Reverse Holo
    2. 554,神奇糖果,123_151
    """
    parts = [part.strip() for part in folder_name.split(",", 3)]
    if len(parts) < 3:
        return None

    source_id, card_name, card_num = parts[:3]
    if not source_id or not card_name or not card_num:
        return None

    return {
        "source_id": source_id,
        "card_name": card_name,
        "card_num": card_num,
        "card_type": parts[3].strip() if len(parts) > 3 else ""
    }


if __name__ == '__main__':
    result = parse_folder_name("3489,妙蛙花&藤藤蛇GX,083_061,Hyper Rare")
    print(result)
    print()