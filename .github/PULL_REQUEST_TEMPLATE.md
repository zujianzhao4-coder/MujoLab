## 变更说明
简述本 PR 解决的问题或新增的能力。

## 关联 Issue
Closes #

## 自测清单
- [ ] `./.venv/bin/python -m pip check` 返回 0 错误
- [ ] `./.venv/bin/python scripts/verify_all.py` 全部模型通过
- [ ] `./.venv/bin/python -m pytest tests -q -p no:cacheprovider` 全部通过
- [ ] `npm --prefix frontend run typecheck && npm --prefix frontend run build` 无错误
- [ ] 未提交大体积二进制网格（`.stl`/`.obj`/`.glb`）或本地密钥文件
