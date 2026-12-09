// Adapted from the existing course assignment style. Blank team fields by request.
#let navy = rgb("#12355c")
#let muted = rgb("#536b80")
#let rule = rgb("#adc0d0")
#let title = "复杂问题的多路检索与小模型策略学习"
#let cover() = {
  set page(margin: (x:25mm, top:27mm, bottom:23mm), header:none, footer:none)
  align(center, image("/模板/assets/ucas-logo-horizontal-2-blue.png", width:88mm))
  v(18mm)
  align(center, text(font:"SimHei", size:26pt)[现代信息检索])
  v(4mm)
  align(center, text(font:"SimHei", size:18pt, fill:navy)[#title])
  v(4mm)
  align(center, text(size:13pt,fill:muted)[2026 年秋季学期　课程大作业实验报告])
  v(24mm)
  set text(size:11pt)
  table(
    columns:(21mm,28mm,41mm,1fr), align:center+horizon, inset:5pt,
    stroke:none, rows: (11mm,) + (13mm,) * 6,
    table.hline(stroke:1pt + navy),
    table.header([角色],[姓名],[学号],[具体分工]),
    table.hline(stroke:0.6pt + navy),
    ..range(6).map(i => (if i==0 {[组长]} else {[组员]},[],[],[],table.hline(stroke:.4pt+rule))).flatten(),
  )
  v(1fr)
  align(center,text(size:10pt, fill:muted)[中国科学院大学　·　2026 年 12 月])
}
#let layout(body) = {
  set document(title:title, author:"现代信息检索课程小组")
  set text(font:("Times New Roman","STFangsong","Songti SC","SimHei"),size:11.5pt,lang:"zh")
  set page(paper:"a4",margin:(x:24mm,top:26mm,bottom:25mm),
    header: [#set text(size:9.5pt,fill:muted)
      中国科学院大学　·　现代信息检索 #h(1fr) #title
      #v(2pt)#line(length:100%,stroke:.5pt+rule)],
    footer: context [#line(length:100%,stroke:.5pt+rule)
      #set text(size:9.5pt,fill:muted)
      IR2026-BCP-200-v1 #h(1fr) #str(counter(page).get().first()-1)])
  set par(justify:true,leading:0.55em,spacing:0.76em)
  show heading: set text(font:("SimHei","Times New Roman"),fill:navy)
  show heading.where(level:1): set text(size:17pt)
  show heading.where(level:2): set text(size:13pt)
  show raw: set text(font:("Menlo","SimHei"),size:9pt)
  show strong: set text(font:("SimHei","Times New Roman"))
  set table(stroke:none,inset:(x:4pt,y:4pt))
  cover()
  body
}
#let tab(widths, names, cells, fs:10pt) = block(width:100%,breakable:false)[
  #set text(size:fs)
  #table(columns:widths, align:(x,y)=>if x==0 {left+horizon} else {center+horizon},
    fill:(x,y)=>if y==0 {rgb("#e8eff5")} else if calc.odd(y) {white} else {rgb("#f5f7f9")},
    table.hline(stroke:.9pt+navy),table.header(..names),table.hline(stroke:.5pt+rule),
    ..cells,table.hline(stroke:.8pt+navy))
]
