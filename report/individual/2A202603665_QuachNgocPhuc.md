# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Quách Ngọc Phúc.
- MSSV: 2A202603665.
- Tên và MSSV được suy ra từ tên repo; học viên cần xác nhận trước khi nộp.
- Repo: https://github.com/quachphucbk/K5-L3A-Track3-Day18-QuachNgocPhuc-2A202603665-MemorySystems4Agent
- Môi trường chạy thật: Python 3.12.16, Darwin 25.6.0; chi tiết trong `../../lab/results/environment.txt`.
- Commit nền: `fab9df1fdb1654067011e421e7fe56078792d5dc`. Các thay đổi CP1–CP5 chạy trong working tree chưa commit, vì vậy không coi commit nền là commit bài hoàn thiện. SHA-256 source đã chạy nằm trong `../../lab/results/source-sha256.txt`. Cần ghi thêm commit nộp bài sau khi commit.
- Tên repo hiện có `L3A`; tài liệu yêu cầu `L34`. Cần đối chiếu tên repo với hướng dẫn trước khi nộp.

Từ root repo trên macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q
python lab/tools/test_lab.py lab/tests/student -q
python lab/tools/test_lab.py -q
python lab/src/benchmark.py
```

## Thiết kế CP1–CP3

`memory_store.estimate_tokens` dùng `(len(text.strip()) + 3) // 4`, chuỗi rỗng trả 0. Đây là ước lượng ký tự dùng chung, không phải tokenizer của provider.

Baseline giữ `SessionState.messages` trên RAM riêng theo thread; không compact, không đọc/ghi hồ sơ. Cùng thread có thể dựng lại fact từ user messages; thread mới hay instance mới không có lịch sử. Mỗi thread ID có một user sở hữu; tái sử dụng ID với user khác bị từ chối bằng ValueError.

`UserProfileStore` lưu UTF-8 ở `profiles/<user>/User.md`. ID chỉ chứa chữ, số, gạch dưới/gạch ngang; kiểm tra đường dẫn resolve nằm dưới root, bao gồm trường hợp symlink ra ngoài. CRUD có đọc rỗng khi chưa có file, edit đúng một lần và đo byte UTF-8. `facts`/`update_facts` đọc và cập nhật các dòng `- field: value`, giữ Markdown ngoài các field được quản lý.

`extract_profile_updates` dùng mẫu lời khẳng định ngôi thứ nhất bằng tiếng Việt. Câu hỏi và các mệnh đề phủ định, đùa, giả định, đi họp/công tác bị bỏ qua. Fact xuất hiện sau thay field trước. Cách này xử lý được correction rõ ràng như “không còn ở Vinh, giờ tôi sống ở Hội An”, nhưng chưa hiểu đầy đủ ngôn ngữ tự nhiên, mệnh đề rút gọn hay mọi cách diễn đạt preference.

`CompactMemoryManager` giữ recent messages và summary theo thread. Vượt ngưỡng và có lịch sử cũ mới nén, tăng counter; recent giữ nguyên nội dung/thứ tự. Summary ưu tiên fact có cấu trúc, kế thừa summary cũ và giữ một số đoạn ghi chú ngắn tối đa 96 ký tự mỗi đoạn. Ngưỡng là điều kiện kích hoạt, không phải trần cứng. Một message/recent quá dài vẫn có thể vượt ngưỡng.

Advanced thực hiện extraction → cập nhật profile → append user → đo prompt → sinh response → append assistant → cộng counter. Khi trả lời recall, kết hợp summary/recent và để profile hiện tại có ưu tiên cao nhất. Instance mới đọc lại hồ sơ từ đĩa. Câu trả lời hiện liệt kê fact đã biết, chưa thực sự tuân thủ mọi yêu cầu phong cách như 3 bullet.

## Hai bảng benchmark CP4

Kết quả nguyên văn từ `../../lab/results/benchmark.txt`; bản chạy thứ hai ở `../../lab/results/benchmark-repeat.txt` giống hệt bản đầu.

## Standard benchmark
10 conversations / 101 training turns / 14 recall questions

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                3309 |                     14906 |                  0.000 |              0.000 |                       0 |             0 |
| Advanced |                3534 |                     17743 |                  0.536 |              2.679 |                     109 |             0 |

## Long-context stress benchmark
1 conversations / 16 training turns / 3 recall questions

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2659 |                     22279 |                  0.000 |              0.000 |                       0 |             0 |
| Advanced |                2985 |                      8352 |                  0.667 |              3.333 |                     359 |             8 |

Quality = 5 × recall; averaged over recall responses. Token estimates include recall turns.
Offline substring scoring does not measure semantic correctness or API billing.

Recall chuẩn hóa NFC và casefold, rồi kiểm tra chuỗi con: đủ mọi chuỗi kỳ vọng = 1, có một phần = 0.5, không có hoặc expected rỗng = 0. Recall score là trung bình trên câu recall. Quality = 5 × recall_points; quality trung bình cũng chỉ trên recall, không phải đánh giá ngữ nghĩa độc lập.

Agent tokens only cộng user + assistant mỗi lượt đúng một lần. Prompt tokens processed cộng context thực sự dùng mỗi lượt: Baseline là toàn lịch sử và user hiện tại; Advanced là profile + summary + recent (user hiện tại đã có trong recent), không có system prompt. Tính cả training và recall trong counters. Memory growth là tổng byte profile của tất cả user sau suite trừ trước suite. Compactions cộng tất cả training và recall threads.

Mỗi agent trong mỗi suite được tạo mới với TemporaryDirectory, không xóa state thật. Nạp xong mỗi conversation thì hỏi recall ngay, mỗi câu có thread mới; profile vẫn giữ giữa các conversation trong cùng suite. Expected chỉ truyền vào scoring, không đưa vào agent. State tạm được tự dọn.

## Phân tích và test CP5

Standard: Advanced xử lý 17.743 prompt token so với 14.906 của Baseline, tăng khoảng 19,0%. Không có compact vì thread ngắn chưa vượt ngưỡng mặc định; profile và response recall dài hơn tạo overhead. Agent tokens cũng tăng từ 3.309 lên 3.534.

Stress: Advanced xử lý 8.352 prompt token so với 22.279 của Baseline, giảm khoảng 62,5%, có 8 lần compact. Agent tokens lại tăng từ 2.659 lên 2.985; giảm context lặp lại khác với giảm lượng văn bản hội thoại sinh ra.

Baseline recall bằng 0 ở thread mới là hành vi đối chứng mong đợi. Advanced có recall 0,536 Standard và 0,667 Stress, chưa hoàn chỉnh. Mẫu extraction bảo thủ bỏ sót fact hoặc lấy giá trị quá rộng; pass test cố định không đồng nghĩa nhớ đủ dataset hoặc hội thoại bất kỳ. Memory growth 109/359 byte chỉ là kích thước profile, không đo RAM của lịch sử/summary và không bảo đảm nội dung đầy đủ.

Summary có thể mất ý, thông tin định lượng và nội dung không thuộc field. Profile sai có thể được giữ bền qua nhiều phiên. Lưu ghi chú ngoài field vẫn có thể chứa văn bản cũ dù response ưu tiên field mới. Recall chuỗi con có thể cho điểm dù câu trả lời phủ định fact, chứa mâu thuẫn hoặc không tuân thủ style. Các số token không phải hóa đơn API, các phản hồi offline không đại diện chất lượng LLM thật.

Bốn test bắt buộc trong `lab/tests/student/test_agents.py`:

1. CRUD hồ sơ: persist qua store mới, edit một lần, chuỗi không thấy, user isolation và byte UTF-8.
2. Compact: kích hoạt nhiều lần, giữ đúng recent, giữ tên cũ qua summary, giảm kích thước phần cũ và tách thread.
3. Cross-session: Baseline nhớ thread cũ và quên thread mới; Advanced instance mới nhớ tên/nơi ở; không lẫn user.
4. Prompt-load: cùng luồng dài cho hai agent, Advanced compact nhiều lần và tổng prompt nhỏ hơn, vẫn recall tên ở thread mới.

Thêm 13 test ngoài dataset ở bốn file `test_memory_cp1.py`, `test_baseline_cp2.py`, `test_advanced_cp3.py`, `test_benchmark_cp4.py`: symlink escape, correction/nhiễu, keep_messages=0, bản sao context, exact counters, tính xác định, hồ sơ ghi chú, suite rỗng, nhiều user và giới hạn substring scoring.

Trong quá trình triển khai, nhận ra summary có thể giữ fact vừa trích dưới cả dạng field và ghi chú nguyên văn, làm giữ lại câu correction có giá trị cũ. Đã chỉ thêm context cue khi message không tạo updates. Test correction và nén nhiều lần kiểm tra field mới; đây chưa phải bảo đảm loại bỏ mọi mệnh đề lỗi thời khỏi ghi chú tự do.

Bằng chứng chạy thật:

- `../../lab/results/pytest-core.txt`: 27 passed.
- `../../lab/results/pytest-student.txt`: 17 passed.
- `../../lab/results/pytest-all.txt`: 64 passed, gồm 20 kiểm tra hạ tầng.
- `../../lab/results/frozen.txt`: 39/39 file khóa khớp.
- Hai log benchmark giống nhau trên state sạch.

## Bonus và tự đánh giá

Không thực hiện bonus. Không có confidence threshold, decay hay live provider đã kiểm chứng; B1–B3: 0/10.

Tự đánh giá kỹ thuật sơ bộ, không phải điểm TA: C1 5/5; C2 10/10; C3 15/15; C4 10/10; C5 10/15 do recall chưa đủ; C6 6/10 do extraction còn hạn chế; C7 10/10; C8 10/10; C9 5/5; C10 5/10 do còn thiếu commit cuối và xác nhận/giải thích độc lập của học viên. Tổng dự kiến 86/100, bonus 0/10. Cần TA đọc code/vấn đáp để xác định điểm thực tế.

Phần còn lại trước nộp: học viên tự đọc và giải thích code/test, xác nhận thông tin cá nhân, xem lại recall còn thiếu, kiểm tra tên repo L34, commit/push, ghi commit cuối và tự nộp link LMS. Chưa thực hiện các bước này trong phiên hỗ trợ.

## AI, tài liệu tham khảo và khó khăn

Nguồn tham khảo: README, docs/contracts.md, docs/CHECKPOINTS.md, docs/student_guide.md, docs/RULES.md, docs/RUBRIC.md, docs/SUBMISSION.md; helper vi_text.py và interface scaffold. Không dùng dịch vụ live hoặc số liệu kiểm chứng của bản đề làm log học viên.

Khó khăn chính là phân biệt fact ổn định/correction/nhiễu và cân bằng nén với bảo toàn nội dung. Thiết kế hiện ưu tiên một mô phỏng xác định có thể kiểm thử; việc nâng coverage extraction và tuân thủ response style vẫn cần cải thiện. Những kết quả trên được kiểm tra tự động trong môi trường hiện tại; học viên cần chạy lại và tự trình bày được từng quyết định.
