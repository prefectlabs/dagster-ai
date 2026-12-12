# Context engineering is data engineering

*Dagster Context · A proposal for the Dagster team*

## 1. Where does Dagster come in?

If you were building an AI application tomorrow, at what point would it occur to you to reach for Dagster?

I’d love for the answer to be, “As soon as I need it to know something about my business.”

Think about what it takes to put a number on a dashboard. Someone has to figure out where the data comes from, what it means, how often it changes, and whether we trust it. We’ve built a product around the idea that the result of all that work is an asset.

Now take the same company and give it a support agent. The agent needs to know what customers have asked, which answers are current, and what it’s allowed to see. That information is part of what we call the agent’s context.

I think preparing and maintaining that context is one of the most interesting data engineering problems we can help people solve. I’m proposing a Python library called Dagster Context. I want to show you where the idea came from, what we’ve built so far, and how we could decide whether to support it.

## 2. The second consumer

We’ve always been able to count how many support tickets came in last week. There’s a timestamp on every ticket. The question the product team actually wants to ask is, “What are people having trouble with since we shipped the new release?”

The answer is in the same table. It’s just buried in a column called `body`.

With a language model, we can read that column at the scale of the whole inbox. We can give the product team a new column called `topics` and let them ask that question in SQL.

Now they can see whether questions about security went up after the release. And we have a familiar data engineering problem. How do we keep that column accurate and up to date?

A month later we want an AI assistant that can pull up similar tickets while a support rep is writing a response. It needs those same tickets. It could use those same topics. And we have to decide, all over again, which parts of a customer conversation we’re comfortable sharing with a model.

That’s the moment I care about. We’ve solved a data problem once. How do we make the answer available to the next application?

## 3. What we learned at Prefect

At Prefect we built a Python library called Marvin. We spent a lot of time figuring out how people wanted to work with language models. One of the most useful things to come out of that work was a very small vocabulary.

Take a ticket that says, “Does pricing include a security review?”

If I’m routing it, I need **one team** to own it. That’s `classify`. If I’m building the report, I want **both topics** to show up. That’s `label`. If the customer mentions three products, I might want a row for every one of them. That’s `extract`.

Those names tell the next person what they can do with the result. Can I join it to my teams table? Can I count it in more than one category? Did I just turn one row into several?

I’ve wanted a home for that work for a long time. And I think it belongs in the place where we already define what our data means and who can use it.

## 4. Dagster Context

That’s the idea behind **Dagster Context**. The prototype is a spiritual successor to Marvin. You can try those operations in a notebook, then put the very same calls inside an ordinary Dagster asset.

Go back to the inbox. We can remove contact details as we read the tickets, before we store a copy or call a model. We can label each ticket once and give the product team a table they can query. For the assistant, we can add an embedding, a column of numbers that lets us search for related text even when the words are different.

Now the assistant can look up “past invoices” and find the question about billing history. Product can count security questions. Both are working from the same prepared data.

If the privacy policy changes, we know which datasets depend on the text. If we switch search models, we can rebuild just the search data. We get to make those decisions once for everyone who uses the result.

## 5. What would we actually support?

You can write all of that in a Dagster asset today. So why should we build anything?

Imagine someone on the product team tells you that security questions doubled last week. Did something go wrong with the release? Or did somebody change what counts as a security question?

To investigate, I want to find the run that produced the report. I want to know which model ran, which definition of “security” it used, and which tickets it put in that category. I want to be able to try yesterday’s definition on the same tickets. Then I can tell product what happened.

We already have a precedent. Dagster’s OpenAI integration records model usage on assets. A shared vocabulary lets us go further. When we know the operation is `label`, we can distinguish the number of tickets we processed from the number of judgments we made and the number of requests we paid for. Every team would get those answers without writing its own instrumentation.

The prototype records usage, model versions and references to the decisions behind a run. We’d still need to keep the historical ticket data and labeling policy to replay that comparison. That’s a good division of labor. Pydantic AI connects to providers. Dagster Context supplies the operations and records what they did. Dagster manages the datasets and their dependencies. We can try this as an optional package without changing Dagster core.

## 6. The test is what happens when the data changes

In a second example, we built a reminder queue from customer calls and email. A new message arrives saying a task is done. We want the agent to stop reminding someone to do it.

In the local prototype, that update took two status decisions. We reused the tasks we’d already found in the transcript. When we deliberately introduced a bad prediction, a Dagster check blocked the update and the agent withheld the unapproved answer.

We used synthetic data. We know we can isolate a change and stop a bad update. We still need to find out how often the model gets it right on real documents and how much review that leaves for a person.

## 7. One pipeline, two consumers

I’d like to try this with a team that already has a document pipeline. Let them build the dataset they need, then give a second engineer a different use for it.

How much work do they get to reuse? Can they tell which data went to which model? When a result is wrong, can they find it, correct it and refresh just the part that changed? We should measure that alongside accuracy, review volume and real cost.

If that works, the next time someone wants to build an AI application on company data, they can start by asking, “What do we already have in Dagster?”
