# Трефа · Карта проекта

[Открыть интерактивную карту](graph.html) · [Данные графа](graph.json) · [Диагностика](diagnostics.json)

В 141 файле Graphify выделил **2 473 узла, 7 339 связей и 106 групп**. В карте есть код, тесты, документация и значок приложения. Введите в поле поиска `TableMemory` или `turn` и выберите узел, чтобы увидеть его соседей и исходный файл. Карта работает без сервера и доступа к интернету.

## Главные узлы

Больше всего связей у `turn()` (195), `read_table()` (93), `now()` (92) и `TableMemory` (86). В подсчёт входят тесты.

## Неочевидные связи

- `TableMemory` хранит свои ходы через `OwnPlays`. Оба класса связывают стратегию с историей партии.
- Тесты диагностики зависаний вызывают `read_table()`. Их можно использовать при проверке изменений распознавания.

## Вопросы по графу

- Как `turn()` использует подсчёт карт соперника при выборе хода?
- Какие проверки зависят от повторного чтения стола?

## Как проверить подсчёт карт

1. [Создание памяти ходов](../strategy.py#L227) и [повторное создание при неопределённом козыре и пустом столе или первом ходе](../strategy.py#L432) используют [OwnPlays](../turn_history.py#L393). Связь помечена в графе как предположение и подтверждается исходным кодом. В [тестах памяти](../tests/test_strategy_memory.py#L22) создаётся экземпляр TableMemory.
2. [Метод observe](../strategy.py#L500) вызывает [подсчёт карт в руке соперника](../strategy.py#L230). [Список известных карт](../strategy.py#L528) и [оценка количества](../strategy.py#L537) записываются в состояние игры при выполнении условий метода.
3. [При первом ходе](../live_turns.py#L929) функция turn передаёт известные карты и оценку количества в [strategy.plan](../strategy.py#L924). В отсутствие данных используются пустой набор известных карт и неопределённое количество.
4. [Проверка диагностики](../tests/test_stall_diagnostics.py#L29) обращается к [чтению стола](../table_view.py#L2305). На карте рядом с этой функцией отображаются и потребители, и зависимости. Направление вызова следует проверять по исходному коду.

## Границы анализа

- Включены 134 файла кода, шесть документов и одно изображение. Каталог data исключён. Вне карты остались 15 файлов неподдерживаемых форматов — 6 ONNX, 5 CMD, 3 TSV и 1 CSS.
- В исходной выборке Graphify обнаружил 715 связей без найденного узла, включая импорты внешних библиотек, и две ссылки узлов на себя. Для одних и тех же пар узлов объединились бы 162 связи в направленном графе или 168 в выбранном ненаправленном. Эти числа не суммируются. В итоговом JSON у каждой связи есть оба узла. Часть зависимостей могла потеряться при сборке.
- Из 7 339 связей 326 выведены косвенно. Две из них не подтвердились. В [runtime.py](../card_vision/runtime.py#L65) footer передаётся как параметр, в [tune_locations.py](../card_vision/tune_locations.py#L23) valid обозначает список. Прямых оснований связывать их с функциями панели Telegram и аккаунтов нет. Исходная разметка Graphify сохранена для воспроизводимости.
- Оценка Graphify для четырёх типовых запросов составила около 1 625 токенов на запрос. Для сравнения он оценивает корпус по 50 слов на узел, что даёт 123 650 слов. При сканировании файлов получено около 138 094 слов. Фактический расход токенов агентов недоступен. Нули в cost.json и в автоматически созданном отчёте означают отсутствие измерения.
- Папка `graphify-out/` записана в рабочее дерево Git. Её можно добавить в .gitignore или выбрать только нужные файлы для команды. Перед публикацией проверьте содержимое отчёта, графа и кэша.

---

## Graph Report - Trefa  (2026-12-21)

## Corpus Check
- 141 files · ~138,094 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 15 file(s) not represented in the graph (top: .onnx 6, .cmd 5, .tsv 3)

## Summary
- 2473 nodes · 7339 edges · 106 communities (85 shown, 21 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 326 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Создание стола для фарма
- Модули управления VSPhone
- Цикл партии и подкидывание
- Карты и допустимые ходы
- Симуляция и её состояние
- Распознавание экранов игры
- Учётные данные Windows
- Управление ходами на телефоне
- Зависимости проверок игровых ходов
- Подсчёт карт соперника
- Выбор и подтверждение защиты
- Управление телефонами и балансом
- Сравнение игровых стратегий
- Рабочая база и настройки
- Веб-панель продавца
- Восстановление позиции после подкидывания
- Приём и учёт заказов
- История стола и ходов
- Повторное чтение неполной руки
- Сканирование карт на столе
- Обучение локатора карт
- Восстановление связи с телефоном
- Тесты переподключения во время игры
- Сканирование и замеры производительности
- Поиск стола и приглашения
- Запись кадров для обучения
- Команды и снимки VSPhone
- Проверка настройки новых телефонов
- Повторная проверка перед козырем
- Проверка паса и краёв стола
- Сохранение состояния стола
- Данные для обучения распознаванию
- Восстановление двух телефонов
- Скорость получения снимков
- Оценка точности распознавания
- Нейросети чтения карт
- Запуск моделей в игре
- Восстановление неполного кадра
- Проверка распознавания на записях
- Диагностика ошибок распознавания
- Настройка через Google Play
- Запросы к внешним сервисам
- Подтверждение изменений руки
- Оценка позиции при доборе
- Рабочее меню Telegram
- Разделение плотного веера карт
- Чтение достоинства и козыря
- Проверка выигрышных концовок
- Таблицы и сводки Telegram
- Опрос продаж FunPay
- Меню тренажёра Telegram
- Управление телефоном в браузере
- Обучение модели V2
- Проверка фаз игры JavaScript
- Запись причин зависания
- Планирование хода и угрозы
- Проверка перетаскивания карт
- План защиты нескольких карт
- Защита и подкидывание
- Проверка памяти стола
- Проверка отчётов о паузах
- Воспроизведение сохранённых кадров
- Распознавание экрана Google Play
- Параллельная проверка первого хода
- Подпись запросов и время
- Обмен с Telegram
- Задержка подтверждения хода
- Стратегия по истории партии
- Восстановление по видимым картам
- Проверка доступа к сервисам
- Согласование чтений веера
- Проверка повторной защиты
- Тесты команд Android
- Проверка масти при подкидывании
- Расчёт продолжений партии
- Проверка экрана магазина
- Обучение сети уголков
- Память карт в руке
- Восстановление после защиты
- Сверка итогов и возвратов
- Карты на левом краю
- Перекрытая кнопка «Бито»
- Обработка отклонённых ходов
- Локальный HTTP-сервер
- Поиск победы в концовке
- Повтор зависшего хода
- Ожидание ответа VSPhone
- Чтение страницы продаж
- Память перекрытых пар
- Защита у края стола
- Проверка цикла автопилота
- Повторные попытки отбиться
- Правила карточной дуэли
- Оценка поздних ходов
- Проверка перекрытых карт
- Обрезанная кнопка «Бито»
- Условия завершения атаки
- Изоляция партий разных телефонов
- Подтверждение по новому кадру
- Сохранение козыря при доборе
- Чат покупателя FunPay
- Подкидывание перед добором
- Пас в конце партии
- Память руки в автопилоте
- Проверка доступа к HTTP-серверу

## God Nodes (most connected - your core abstractions)
1. `turn()` - 195 edges
2. `read_table()` - 93 edges
3. `now()` - 92 edges
4. `TableMemory` - 86 edges
5. `beats()` - 63 edges
6. `setup()` - 63 edges
7. `Port` - 61 edges
8. `play()` - 60 edges
9. `screen()` - 58 edges
10. `view()` - 57 edges

## Surprising Connections (you probably didn't know these)
- `infer()` --indirect_call--> `footer()`  [INFERRED]
  card_vision/runtime.py → tg_panel.py
- `check()` --indirect_call--> `valid()`  [INFERRED]
  card_vision/tune_locations.py → accounts.py
- `PublicHistory` --uses--> `TableMemory`  [INFERRED]
  tests/test_strategy_memory.py → strategy.py
- `Чтение стола через read_live_table` --references--> `read_live_table()`  [EXTRACTED]
  card_vision/V3.md → table_view.py
- `capture()` --calls--> `read_table()`  [EXTRACTED]
  tests/test_stall_diagnostics.py → table_view.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Подключения одного профиля Windows** — readme_vault, readme_telegram, readme_vsphone, readme_funpay [EXTRACTED 1.00]

## Communities (106 total, 21 thin omitted)

### Community 0 - "Создание стола для фарма"
Cohesion: 0.08
Nodes (15): setup_ok(), money_text(), public_stake(), FarmCreate, label(), lobby(), profile(), ready() (+7 more)

### Community 1 - "Модули управления VSPhone"
Cohesion: 0.06
Nodes (10): board(), draft(), money(), quantity(), PreviewUnavailable, run(), date(), Облачные телефоны VSPhone (+2 more)

### Community 2 - "Цикл партии и подкидывание"
Cohesion: 0.06
Nodes (19): landmarks(), move(), require(), settle(), SingleGame, capture(), post(), Stop (+11 more)

### Community 3 - "Карты и допустимые ходы"
Cohesion: 0.05
Nodes (33): beats(), cover_suits(), visible_moves(), _attack_suit_read(), _before_trump(), _checked_take(), _compatible_card(), _compatible_read() (+25 more)

### Community 4 - "Симуляция и её состояние"
Cohesion: 0.10
Nodes (15): boolean(), checkpoint(), config(), gross(), integer(), log(), message(), now() (+7 more)

### Community 5 - "Распознавание экранов игры"
Cohesion: 0.05
Nodes (19): analyze(), _counter(), decode(), _digit(), _fraction(), _normalize(), _phase(), profile_values() (+11 more)

### Community 6 - "Учётные данные Windows"
Cohesion: 0.06
Nodes (25): connect(), load(), manage(), prompt(), remember(), valid(), ask_vsphone(), main() (+17 more)

### Community 7 - "Управление ходами на телефоне"
Cohesion: 0.10
Nodes (7): balance_due(), Check, _counters(), note(), Port, defence_key(), ocr()

### Community 8 - "Зависимости проверок игровых ходов"
Cohesion: 0.11
Nodes (3): _start_ocr(), scan(), canvas()

### Community 9 - "Подсчёт карт соперника"
Cohesion: 0.09
Nodes (15): TableMemory, Counting, view(), hidden(), sent(), CardHistory, confirmed(), queen() (+7 more)

### Community 10 - "Выбор и подтверждение защиты"
Cohesion: 0.08
Nodes (12): confirm_defence(), turn(), AllDefences, frame(), adjacent(), SeparateTargets, LargeFan, memory() (+4 more)

### Community 11 - "Управление телефонами и балансом"
Cohesion: 0.07
Nodes (10): monitor(), _OCRPool, _OCRWorker, capture(), Balances, profile(), Parallel, read() (+2 more)

### Community 12 - "Сравнение игровых стратегий"
Cohesion: 0.07
Nodes (8): _index(), _Limit, compare(), decide(), duel(), reference(), _projection(), _SearchLimit

### Community 13 - "Рабочая база и настройки"
Cohesion: 0.12
Nodes (3): day_start(), Live, connected()

### Community 14 - "Веб-панель продавца"
Cohesion: 0.12
Nodes (44): api(), blank(), box, cache, chart(), cloud(), compact(), create() (+36 more)

### Community 15 - "Восстановление позиции после подкидывания"
Cohesion: 0.08
Nodes (13): confirm_throw(), throw_key(), dealt(), overlap(), OwnOverlap, Duplicates, lead(), OpeningAnimation (+5 more)

### Community 16 - "Приём и учёт заказов"
Cohesion: 0.08
Nodes (7): clear_unplayed(), identifier(), now(), poll(), paid(), RealFlow, capture()

### Community 17 - "История стола и ходов"
Cohesion: 0.09
Nodes (5): BoardMemory, _clean(), Drag, _other_suit(), OwnPlays

### Community 18 - "Повторное чтение неполной руки"
Cohesion: 0.08
Nodes (14): _compact_fan(), _extra_index(), _footer(), _pass_candidate(), read_table(), _recover_gap(), _reread_large_hand(), _rescan_fan() (+6 more)

### Community 19 - "Сканирование карт на столе"
Cohesion: 0.10
Nodes (14): _board_black_suit(), _masks(), _read_board(), _recover_pair(), _remove_rim_flecks(), _scan(), _trump_and_stock(), distorted() (+6 more)

### Community 20 - "Обучение локатора карт"
Cohesion: 0.10
Nodes (21): export(), restore(), grid(), Landmarks, patches(), train(), validate(), Net (+13 more)

### Community 21 - "Восстановление связи с телефоном"
Cohesion: 0.14
Nodes (7): _direct_turn(), _full_turn(), Link, position(), _readable(), UnconfirmedDrag, _card_at()

### Community 22 - "Тесты переподключения во время игры"
Cohesion: 0.12
Nodes (8): defence(), outage(), Recovery, capture(), capture(), unavailable(), capture(), call()

### Community 23 - "Сканирование и замеры производительности"
Cohesion: 0.13
Nodes (12): benchmark(), match(), build(), extract(), build(), check(), audit(), frames() (+4 more)

### Community 24 - "Поиск стола и приглашения"
Cohesion: 0.08
Nodes (21): norm(), find(), cash(), lobby_opponent(), lobby_stakes(), net_winnings(), phrase(), pick() (+13 more)

### Community 25 - "Запись кадров для обучения"
Cohesion: 0.12
Nodes (14): encode(), TrainingCapture, arm(), base(), Capture, code(), disarm(), main() (+6 more)

### Community 26 - "Команды и снимки VSPhone"
Cohesion: 0.12
Nodes (12): game_status(), BeforeDispatch, Controller, download(), image_info(), NoRedirect, one(), PhoneError (+4 more)

### Community 27 - "Проверка настройки новых телефонов"
Cohesion: 0.19
Nodes (5): inspect_phone(), cancel(), resume(), view(), Onboarding

### Community 28 - "Повторная проверка перед козырем"
Cohesion: 0.12
Nodes (9): AttackSuit, game100(), BeforeTrump, PartialHands, rescan(), defence(), scans(), frame() (+1 more)

### Community 29 - "Проверка паса и краёв стола"
Cohesion: 0.12
Nodes (10): play(), extra(), overlap(), PassReplay, played(), SpadeReplay, RightEdge, read() (+2 more)

### Community 30 - "Сохранение состояния стола"
Cohesion: 0.12
Nodes (8): decode(), encode(), _faces(), _ink(), _toolbar(), _touching_deck(), _button(), TableSnapshot

### Community 31 - "Данные для обучения распознаванию"
Cohesion: 0.14
Nodes (13): evaluate(), corner(), manifest(), prepare(), extract(), read_image(), region(), fit() (+5 more)

### Community 32 - "Восстановление двух телефонов"
Cohesion: 0.12
Nodes (9): classify(), ParallelRecovery, capture(), lose_second(), drop_status(), lost_between_checks(), reappear(), next_table() (+1 more)

### Community 33 - "Скорость получения снимков"
Cohesion: 0.12
Nodes (6): OCRTests, PreviewTests, response(), TimingTests, PreviewChannel, wait_for_frame()

### Community 34 - "Оценка точности распознавания"
Cohesion: 0.18
Nodes (9): benchmark(), report(), shift(), test_set(), glyphs(), evaluate(), compose(), probabilities() (+1 more)

### Community 35 - "Нейросети чтения карт"
Cohesion: 0.12
Nodes (9): Locator, peaks(), Mark, CornerReader, clipped(), dense(), fill_gaps(), FullVision (+1 more)

### Community 36 - "Запуск моделей в игре"
Cohesion: 0.11
Nodes (9): fan_targets(), _load(), _load_trump(), read_trump(), scan(), infer(), Session, TrumpReader (+1 more)

### Community 37 - "Восстановление неполного кадра"
Cohesion: 0.14
Nodes (5): _faint_hand(), recover_frame(), FrameRecovery, LiveReading, photo()

### Community 38 - "Проверка распознавания на записях"
Cohesion: 0.14
Nodes (13): Первая модель уголков карт, Журнал полных кадров VSPhone, V2 · поиск и чтение уголков, Регрессионная проверка распознавания рук, Чтение стола через read_live_table, V3 · распознавание плотной руки, Архивы пауз и успешных ходов, Автофарм на нескольких телефонах (+5 more)

### Community 39 - "Диагностика ошибок распознавания"
Cohesion: 0.14
Nodes (3): card_map(), canvas(), jpeg()

### Community 40 - "Настройка через Google Play"
Cohesion: 0.22
Nodes (17): _poll_phone(), stop_job(), _advance(), _available(), candidates(), _finish(), _help(), _new() (+9 more)

### Community 41 - "Запросы к внешним сервисам"
Cohesion: 0.16
Nodes (13): count_offers(), page(), ConnectionNotMade, ExternalError, fetch(), RateLimited, sales(), TemporaryError (+5 more)

### Community 42 - "Подтверждение изменений руки"
Cohesion: 0.20
Nodes (5): confirm_lead(), _consistent_hand(), after_queen(), HandHistory, view()

### Community 43 - "Оценка позиции при доборе"
Cohesion: 0.14
Nodes (7): advance(), power(), run(), value(), _ending_features(), _ending_logit(), DrawValue

### Community 44 - "Рабочее меню Telegram"
Cohesion: 0.25
Nodes (3): name_of(), pairs(), Panel

### Community 45 - "Разделение плотного веера карт"
Cohesion: 0.12
Nodes (7): _aligned_ranks(), _interrupted_fan(), _isolated_indices(), _regular_centers(), _separate_fan(), DenseRanks, CrowdedFan

### Community 46 - "Чтение достоинства и козыря"
Cohesion: 0.15
Nodes (11): _blob(), _check_rank_shape(), _features(), _parts(), _rank(), _rank_slots(), _read_trump(), _suit() (+3 more)

### Community 47 - "Проверка выигрышных концовок"
Cohesion: 0.20
Nodes (4): scores(), endgame(), VoluntaryPickup, WinProof

### Community 48 - "Таблицы и сводки Telegram"
Cohesion: 0.19
Nodes (9): amount(), dashboard(), table(), delta(), _farm_stats(), _orders(), rub(), _sales() (+1 more)

### Community 49 - "Опрос продаж FunPay"
Cohesion: 0.14
Nodes (5): epoch(), poll(), reply(), Trade, DataTests

### Community 50 - "Меню тренажёра Telegram"
Cohesion: 0.28
Nodes (7): button(), card(), footer(), money(), number(), orders(), Panel

### Community 51 - "Управление телефоном в браузере"
Cohesion: 0.22
Nodes (15): gamePackages, gamePhase(), gameReport(), openPhone(), cancel(), capture(), checkTask(), clearReport() (+7 more)

### Community 52 - "Обучение модели V2"
Cohesion: 0.18
Nodes (8): augment(), challenge(), head(), metrics(), read_labels(), shifted(), splits(), train()

### Community 53 - "Проверка фаз игры JavaScript"
Cohesion: 0.12
Nodes (9): assert, fs, panel, path, pixels, red, teal, vm (+1 more)

### Community 54 - "Запись причин зависания"
Cohesion: 0.27
Nodes (4): _append_frame(), Recorder, scans(), summary()

### Community 55 - "Планирование хода и угрозы"
Cohesion: 0.17
Nodes (7): opening(), score(), plan(), forecast(), score(), _threats(), PublicEndgame

### Community 56 - "Проверка перетаскивания карт"
Cohesion: 0.23
Nodes (5): CoveredThrow, ExtraCorner, fan(), FastCover, sent()

### Community 57 - "План защиты нескольких карт"
Cohesion: 0.19
Nodes (5): _cover_plan(), cost(), exhaustive(), MultiCover, position()

### Community 58 - "Защита и подкидывание"
Cohesion: 0.14
Nodes (9): _defence(), _partial_cover(), _partial_lead(), _partial_throw(), _throw_boards(), _throw_in(), _valid_card(), _valid_position() (+1 more)

### Community 59 - "Проверка памяти стола"
Cohesion: 0.32
Nodes (4): BoardHistory, frame(), remember(), threw()

### Community 61 - "Воспроизведение сохранённых кадров"
Cohesion: 0.26
Nodes (4): main(), replay(), Result, Replay

### Community 62 - "Распознавание экрана Google Play"
Cohesion: 0.26
Nodes (7): _game(), _Line, _lines(), recognize(), _sheet_header(), _store(), _unique()

### Community 63 - "Параллельная проверка первого хода"
Cohesion: 0.28
Nodes (5): defence(), lead(), LeadSuit, nine(), TenIndices

### Community 65 - "Обмен с Telegram"
Cohesion: 0.30
Nodes (5): telegram(), TelegramBot, tg_call(), command_route(), private_owner()

### Community 66 - "Задержка подтверждения хода"
Cohesion: 0.21
Nodes (3): MissingReceipt, capture(), partial()

### Community 67 - "Стратегия по истории партии"
Cohesion: 0.33
Nodes (3): frame(), history(), PublicHistory

### Community 68 - "Восстановление по видимым картам"
Cohesion: 0.24
Nodes (4): defend(), done(), DoneGeometry, DuplicateHand

### Community 70 - "Согласование чтений веера"
Cohesion: 0.24
Nodes (3): _fan_consensus(), _read_hand(), FanConsensus

### Community 71 - "Проверка повторной защиты"
Cohesion: 0.35
Nodes (3): defended(), DuplicateDefence, position()

### Community 73 - "Проверка масти при подкидывании"
Cohesion: 0.25
Nodes (3): capture(), frame(), ThrowSuits

### Community 74 - "Расчёт продолжений партии"
Cohesion: 0.24
Nodes (5): _continuations(), place(), play(), value(), Tactics

### Community 75 - "Проверка экрана магазина"
Cohesion: 0.42
Nodes (3): PlayScreenTest, row(), request()

### Community 76 - "Обучение сети уголков"
Cohesion: 0.28
Nodes (3): augment(), Net, train()

### Community 78 - "Восстановление после защиты"
Cohesion: 0.39
Nodes (3): FollowDefence, prepare(), recover()

### Community 81 - "Перекрытая кнопка «Бито»"
Cohesion: 0.36
Nodes (3): frame(), ObscuredDone, retry()

### Community 83 - "Локальный HTTP-сервер"
Cohesion: 0.39
Nodes (6): handler(), allowed(), do_GET(), do_POST(), send(), catalog()

### Community 84 - "Поиск победы в концовке"
Cohesion: 0.50
Nodes (7): _bits(), _solve(), finish(), play(), put(), search(), _values()

### Community 85 - "Повтор зависшего хода"
Cohesion: 0.29
Nodes (3): stalled_turn(), compatible(), Retry

### Community 86 - "Ожидание ответа VSPhone"
Cohesion: 0.32
Nodes (3): AwaitingTask, Disconnected, RetryLater

### Community 89 - "Защита у края стола"
Cohesion: 0.36
Nodes (3): frame(), retry(), RimDefence

### Community 91 - "Повторные попытки отбиться"
Cohesion: 0.39
Nodes (4): cover_attempts(), _coverable(), _direct_defence(), retry_cover()

### Community 92 - "Правила карточной дуэли"
Cohesion: 0.33
Nodes (3): choose(), duel(), CardRules

### Community 93 - "Оценка поздних ходов"
Cohesion: 0.43
Nodes (4): _late_scores(), finish(), place(), play()

### Community 95 - "Обрезанная кнопка «Бито»"
Cohesion: 0.48
Nodes (3): clipped(), CroppedDone, scan()

### Community 100 - "Чат покупателя FunPay"
Cohesion: 0.60
Nodes (4): chat_for(), call(), send(), urllib_body()

## Knowledge Gaps
- **1 isolated node(s):** `Знак Trefa (тёмно-зелёная трефа на салатовом фоне)`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 532 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **21 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `turn()` connect `Выбор и подтверждение защиты` to `Цикл партии и подкидывание`, `Управление ходами на телефоне`, `Зависимости проверок игровых ходов`, `Подсчёт карт соперника`, `Сравнение игровых стратегий`, `Рабочая база и настройки`, `Восстановление позиции после подкидывания`, `Восстановление связи с телефоном`, `Повторная проверка перед козырем`, `Проверка паса и краёв стола`, `Сохранение состояния стола`, `Восстановление неполного кадра`, `Проверка распознавания на записях`, `Подтверждение изменений руки`, `Разделение плотного веера карт`, `Опрос продаж FunPay`, `Планирование хода и угрозы`, `Проверка перетаскивания карт`, `План защиты нескольких карт`, `Защита и подкидывание`, `Проверка памяти стола`, `Параллельная проверка первого хода`, `Восстановление по видимым картам`, `Проверка повторной защиты`, `Проверка масти при подкидывании`, `Восстановление после защиты`, `Перекрытая кнопка «Бито»`, `Обработка отклонённых ходов`, `Повтор зависшего хода`, `Память перекрытых пар`, `Защита у края стола`, `Обрезанная кнопка «Бито»`, `Условия завершения атаки`, `Изоляция партий разных телефонов`, `Пас в конце партии`?**
  _High betweenness centrality (0.083) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `TableMemory` (e.g. with `OwnPlays` and `PublicHistory`) actually correct?**
  _`TableMemory` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Знак Trefa (тёмно-зелёная трефа на салатовом фоне)` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Создание стола для фарма` be split into smaller, more focused modules?**
  _Cohesion score 0.08401430030643514 - nodes in this community are weakly interconnected._
- **Why does `beats()` connect `Карты и допустимые ходы` to `Модули управления VSPhone`, `Симуляция и её состояние`, `Зависимости проверок игровых ходов`, `Подсчёт карт соперника`, `Расчёт продолжений партии`, `Выбор и подтверждение защиты`, `Сравнение игровых стратегий`, `История стола и ходов`, `Повторное чтение неполной руки`, `Повтор зависшего хода`, `Восстановление связи с телефоном`, `Планирование хода и угрозы`, `План защиты нескольких карт`, `Защита и подкидывание`, `Повторные попытки отбиться`, `Правила карточной дуэли`, `Оценка поздних ходов`?**
  _High betweenness centrality (0.072) - this node is a cross-community bridge._
- **Should `Модули управления VSPhone` be split into smaller, more focused modules?**
  _Cohesion score 0.06288568909785483 - nodes in this community are weakly interconnected._
- **Why does `read_table()` connect `Повторное чтение неполной руки` to `Цикл партии и подкидывание`, `Карты и допустимые ходы`, `Зависимости проверок игровых ходов`, `Подсчёт карт соперника`, `Выбор и подтверждение защиты`, `Восстановление позиции после подкидывания`, `Сканирование карт на столе`, `Сканирование и замеры производительности`, `Повторная проверка перед козырем`, `Проверка паса и краёв стола`, `Сохранение состояния стола`, `Запуск моделей в игре`, `Восстановление неполного кадра`, `Проверка распознавания на записях`, `Диагностика ошибок распознавания`, `Подтверждение изменений руки`, `Разделение плотного веера карт`, `Проверка выигрышных концовок`, `Запись причин зависания`, `Проверка отчётов о паузах`, `Восстановление по видимым картам`, `Согласование чтений веера`, `Проверка повторной защиты`, `Проверка масти при подкидывании`, `Перекрытая кнопка «Бито»`, `Повтор зависшего хода`, `Память перекрытых пар`, `Защита у края стола`, `Проверка перекрытых карт`, `Условия завершения атаки`, `Пас в конце партии`?**
  _High betweenness centrality (0.053) - this node is a cross-community bridge._