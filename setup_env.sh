#!/usr/bin/env bash
# 创建 .env（可见输入版：粘贴内容会显示在屏幕上，方便确认）
cd "$(dirname "$0")"
if [ -f .env ]; then
  echo ".env 已存在，将覆盖"
fi
read -p "第1步/共2步：粘贴你的 DASHSCOPE_API_KEY，然后回车 > " KEY
echo
echo "第2步：你输入的内容开头是「${KEY:0:12}」，长度 ${#KEY} 字符"
if [ -z "$KEY" ]; then
  echo "错误：内容为空，请重新运行"
  exit 1
fi
printf 'DASHSCOPE_API_KEY=%s\n' "$KEY" > .env
chmod 600 .env
echo "完成！.env 已创建"
