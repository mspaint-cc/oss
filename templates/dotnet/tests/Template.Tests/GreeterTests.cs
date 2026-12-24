namespace Template.Tests;

public class GreeterTests
{
    [Fact]
    public void GreetsByName()
    {
        Assert.Equal("Hello, world", Greeter.Greeting("world"));
    }
}
