#let proposal-header(
  title: "",
  class: "",
  authors: (),
  date: datetime.today().display()
) = {
  block(width: 100%, inset: (bottom: 1em))[
    #text(size: 10pt, weight: "bold", fill: gray.darken(20%))[#upper(class)]
    #v(-0.5em)
    #line(length: 100%, stroke: 0.5pt + gray)

    #set par(justify: false)
    #text(size: 24pt, weight: "bold", tracking: 0.5pt)[#title]

    #grid(
      columns: (1fr, auto),
      gutter: 1em,
      [
        #text(weight: "medium")[*Authors:*] 
        #authors.join([, ])
      ],
      [
        #align(right)[
          #text(weight: "medium")[*Date:*] #date
        ]
      ]
    )
  ]
}